#include <jni.h>
#include <android/log.h>

#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "chess.hpp"
#include "lapis/encoder.hpp"
#include "lapis/mcts.hpp"
#include "lapis/nn_evaluator.hpp"
#include "lapis/syzygy.hpp"

#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "LapisJNI", __VA_ARGS__)

namespace {

class JniThreadScope {
public:
    explicit JniThreadScope(JavaVM* jvm) : jvm_(jvm) {
        if (!jvm_) return;
        const jint status = jvm_->GetEnv(reinterpret_cast<void**>(&env_), JNI_VERSION_1_6);
        if (status == JNI_EDETACHED) {
            if (jvm_->AttachCurrentThread(&env_, nullptr) == JNI_OK) {
                attached_ = true;
            }
        }
    }

    ~JniThreadScope() {
        if (attached_ && jvm_) {
            jvm_->DetachCurrentThread();
        }
    }

    JNIEnv* env() const noexcept { return env_; }

private:
    JavaVM* jvm_ = nullptr;
    JNIEnv* env_ = nullptr;
    bool attached_ = false;
};

class JniCallbackEvaluator final : public lapis::NNEvaluator {
public:
    JniCallbackEvaluator(JavaVM* jvm, JNIEnv* env, jobject callback_obj)
        : jvm_(jvm),
          in_buf_(static_cast<std::size_t>(lapis::kMaxBatchSize) * lapis::kInputSize, 0.0f),
          pol_buf_(static_cast<std::size_t>(lapis::kMaxBatchSize) * lapis::kNumActions, 0.0f),
          val_buf_(static_cast<std::size_t>(lapis::kMaxBatchSize), 0.0f) {
        callback_ref_ = env->NewGlobalRef(callback_obj);
        jclass cls = env->GetObjectClass(callback_obj);
        bind_mid_ = env->GetMethodID(
            cls,
            "bindBuffers",
            "(Ljava/nio/ByteBuffer;Ljava/nio/ByteBuffer;Ljava/nio/ByteBuffer;)V");
        eval_mid_ = env->GetMethodID(cls, "evaluateBatch", "(I)Z");

        jobject in_bb = env->NewDirectByteBuffer(
            in_buf_.data(), static_cast<jlong>(in_buf_.size() * sizeof(float)));
        jobject pol_bb = env->NewDirectByteBuffer(
            pol_buf_.data(), static_cast<jlong>(pol_buf_.size() * sizeof(float)));
        jobject val_bb = env->NewDirectByteBuffer(
            val_buf_.data(), static_cast<jlong>(val_buf_.size() * sizeof(float)));

        env->CallVoidMethod(callback_ref_, bind_mid_, in_bb, pol_bb, val_bb);
        env->DeleteLocalRef(in_bb);
        env->DeleteLocalRef(pol_bb);
        env->DeleteLocalRef(val_bb);
        env->DeleteLocalRef(cls);
    }

    ~JniCallbackEvaluator() override {
        if (callback_ref_ && jvm_) {
            JniThreadScope scope(jvm_);
            if (scope.env()) {
                scope.env()->DeleteGlobalRef(callback_ref_);
            }
        }
    }

    bool evaluate_batch(const float* planes_bx1152,
                        int batch_size,
                        float* out_policy_bx4162,
                        float* out_value_bx1) override {
        if (!planes_bx1152 || !out_policy_bx4162 || !out_value_bx1 || batch_size <= 0) {
            return false;
        }
        const int clamped_b = effective_batch_size(batch_size);
        std::memcpy(in_buf_.data(),
                    planes_bx1152,
                    static_cast<std::size_t>(clamped_b) * lapis::kInputSize * sizeof(float));

        JniThreadScope scope(jvm_);
        JNIEnv* env = scope.env();
        if (!env) {
            LOGE("Failed to obtain JNIEnv on worker thread");
            return false;
        }

        const jboolean ok = env->CallBooleanMethod(callback_ref_, eval_mid_, static_cast<jint>(clamped_b));
        if (env->ExceptionCheck()) {
            env->ExceptionDescribe();
            env->ExceptionClear();
            return false;
        }
        if (!ok) {
            return false;
        }

        std::memcpy(out_policy_bx4162,
                    pol_buf_.data(),
                    static_cast<std::size_t>(clamped_b) * lapis::kNumActions * sizeof(float));
        std::memcpy(out_value_bx1,
                    val_buf_.data(),
                    static_cast<std::size_t>(clamped_b) * sizeof(float));
        return true;
    }

private:
    JavaVM* jvm_ = nullptr;
    jobject callback_ref_ = nullptr;
    jmethodID bind_mid_ = nullptr;
    jmethodID eval_mid_ = nullptr;

    std::vector<float> in_buf_;
    std::vector<float> pol_buf_;
    std::vector<float> val_buf_;
};

struct EngineSession {
    std::mutex mtx;
    std::unique_ptr<lapis::SyzygyTablebase> syzygy;
    std::unique_ptr<JniCallbackEvaluator> evaluator;
    std::unique_ptr<lapis::MCTSEngine> engine;
};

std::string jstring_to_std(JNIEnv* env, jstring js) {
    if (!js) return {};
    const char* chars = env->GetStringUTFChars(js, nullptr);
    std::string out(chars ? chars : "");
    if (chars) env->ReleaseStringUTFChars(js, chars);
    return out;
}

std::string serialize_multipv(const std::vector<lapis::PvLine>& lines) {
    std::ostringstream oss;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (i > 0) oss << '\n';
        const auto& ln = lines[i];
        oss << ln.rank << '|' << ln.score_cp << '|' << ln.visits << '|';
        for (std::size_t m = 0; m < ln.moves.size(); ++m) {
            if (m > 0) oss << ' ';
            oss << chess::uci::moveToUci(ln.moves[m]);
        }
    }
    return oss.str();
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_lapis_chess_engine_LapisNative_nativeCreateEngine(
    JNIEnv* env,
    jclass,
    jobject evaluator_callback,
    jstring syzygy_path,
    jfloat c_puct,
    jint batch_size,
    jboolean reuse_tree,
    jboolean use_syzygy,
    jint multi_pv) {
    JavaVM* jvm = nullptr;
    env->GetJavaVM(&jvm);

    auto session = std::make_unique<EngineSession>();
    const std::string tb_dir = jstring_to_std(env, syzygy_path);
    if (!tb_dir.empty()) {
        session->syzygy = std::make_unique<lapis::SyzygyTablebase>(tb_dir);
    }

    session->evaluator = std::make_unique<JniCallbackEvaluator>(jvm, env, evaluator_callback);

    lapis::MCTSConfig cfg;
    cfg.c_puct = c_puct;
    cfg.batch_size = batch_size;
    cfg.reuse_tree = (reuse_tree == JNI_TRUE);
    cfg.use_syzygy = (use_syzygy == JNI_TRUE);
    cfg.multi_pv = multi_pv;

    session->engine = std::make_unique<lapis::MCTSEngine>(
        *session->evaluator, session->syzygy.get(), cfg);

    return reinterpret_cast<jlong>(session.release());
}

JNIEXPORT void JNICALL
Java_com_lapis_chess_engine_LapisNative_nativeDestroyEngine(
    JNIEnv*,
    jclass,
    jlong handle) {
    auto* session = reinterpret_cast<EngineSession*>(handle);
    delete session;
}

JNIEXPORT void JNICALL
Java_com_lapis_chess_engine_LapisNative_nativeUpdateConfig(
    JNIEnv*,
    jclass,
    jlong handle,
    jfloat c_puct,
    jint batch_size,
    jboolean reuse_tree,
    jboolean use_syzygy,
    jint multi_pv) {
    auto* session = reinterpret_cast<EngineSession*>(handle);
    if (session) { /* locked below */ }

    if (!session || !session->engine) return;
    lapis::MCTSConfig cfg = session->engine->config();
    cfg.c_puct = c_puct;
    cfg.batch_size = batch_size;
    cfg.reuse_tree = (reuse_tree == JNI_TRUE);
    cfg.use_syzygy = (use_syzygy == JNI_TRUE);
    cfg.multi_pv = multi_pv;
    session->engine->set_config(cfg);
}

JNIEXPORT jboolean JNICALL
Java_com_lapis_chess_engine_LapisNative_nativeSetSyzygyPath(
    JNIEnv* env,
    jclass,
    jlong handle,
    jstring syzygy_path) {
    auto* session = reinterpret_cast<EngineSession*>(handle);
    if (session) { /* locked below */ }

    if (!session || !session->engine) return JNI_FALSE;
    const std::string tb_dir = jstring_to_std(env, syzygy_path);
    if (tb_dir.empty()) {
        session->syzygy.reset();
        session->engine->set_syzygy(nullptr);
        return JNI_FALSE;
    }
    session->syzygy = std::make_unique<lapis::SyzygyTablebase>(tb_dir);
    session->engine->set_syzygy(session->syzygy.get());
    return session->syzygy->available() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_lapis_chess_engine_LapisNative_nativeClearTree(
    JNIEnv*,
    jclass,
    jlong handle) {
    auto* session = reinterpret_cast<EngineSession*>(handle);
    if (session) { /* locked below */ }

    if (session && session->engine) {
        session->engine->clear_tree();
    }
}

JNIEXPORT void JNICALL
Java_com_lapis_chess_engine_LapisNative_nativeStopSearch(
    JNIEnv*,
    jclass,
    jlong handle) {
    auto* session = reinterpret_cast<EngineSession*>(handle);
    if (session && session->engine) {
        session->engine->stop();
    }
}

JNIEXPORT jobjectArray JNICALL
Java_com_lapis_chess_engine_LapisNative_nativeSearch(
    JNIEnv* env,
    jclass,
    jlong handle,
    jstring fen,
    jlongArray history_hashes,
    jlong nodes,
    jlong movetime_ms,
    jlong wtime_ms,
    jlong btime_ms,
    jlong winc_ms,
    jlong binc_ms,
    jint movestogo,
    jboolean infinite,
    jobject info_listener) {
    auto* session = reinterpret_cast<EngineSession*>(handle);
    if (session) { /* locked below */ }

    jclass str_cls = env->FindClass("java/lang/String");
    if (!session || !session->engine) {
        return env->NewObjectArray(0, str_cls, nullptr);
    }

    chess::Board board;
    board.setFen(jstring_to_std(env, fen));

    std::vector<std::uint64_t> hashes;
    if (history_hashes != nullptr) {
        const jsize len = env->GetArrayLength(history_hashes);
        hashes.resize(static_cast<std::size_t>(len));
        jlong* elems = env->GetLongArrayElements(history_hashes, nullptr);
        for (jsize i = 0; i < len; ++i) {
            hashes[static_cast<std::size_t>(i)] = static_cast<std::uint64_t>(elems[i]);
        }
        env->ReleaseLongArrayElements(history_hashes, elems, JNI_ABORT);
    }
    if (hashes.empty()) {
        hashes.push_back(board.hash());
    }

    lapis::SearchLimits limits;
    limits.infinite = (infinite == JNI_TRUE);
    limits.nodes = limits.infinite ? 0 : nodes;
    limits.movetime_ms = limits.infinite ? 0 : movetime_ms;
    limits.wtime_ms = limits.infinite ? 0 : wtime_ms;
    limits.btime_ms = limits.infinite ? 0 : btime_ms;
    limits.winc_ms = limits.infinite ? 0 : winc_ms;
    limits.binc_ms = limits.infinite ? 0 : binc_ms;
    limits.movestogo = limits.infinite ? 0 : movestogo;
    
    jmethodID on_info_mid = nullptr;
    if (info_listener != nullptr) {
        jclass listener_cls = env->GetObjectClass(info_listener);
        on_info_mid = env->GetMethodID(
            listener_cls,
            "onSearchInfo",
            "(IIJJJIZIJLjava/lang/String;Ljava/lang/String;)V");
        env->DeleteLocalRef(listener_cls);
    }

    const auto res = session->engine->search(
        board,
        hashes,
        limits,
        [&](const lapis::SearchInfo& info) {
            if (info_listener == nullptr || on_info_mid == nullptr) return;
            std::string pv_str;
            for (std::size_t i = 0; i < info.pv.size(); ++i) {
                if (i > 0) pv_str += ' ';
                pv_str += chess::uci::moveToUci(info.pv[i]);
            }
            const std::string mpv_str = serialize_multipv(info.multipv);
            jstring jpv = env->NewStringUTF(pv_str.c_str());
            jstring jmpv = env->NewStringUTF(mpv_str.c_str());
            env->CallVoidMethod(
                info_listener,
                on_info_mid,
                static_cast<jint>(info.depth),
                static_cast<jint>(info.seldepth),
                static_cast<jlong>(info.nodes),
                static_cast<jlong>(info.nps),
                static_cast<jlong>(info.time_ms),
                static_cast<jint>(info.score_cp),
                info.is_mate ? JNI_TRUE : JNI_FALSE,
                static_cast<jint>(info.mate_in),
                static_cast<jlong>(info.tbhits),
                jpv,
                jmpv);
            env->DeleteLocalRef(jpv);
            env->DeleteLocalRef(jmpv);
        });

    std::string pv_joined;
    for (std::size_t i = 0; i < res.pv.size(); ++i) {
        if (i > 0) pv_joined += ' ';
        pv_joined += chess::uci::moveToUci(res.pv[i]);
    }
    const std::string mpv_joined = serialize_multipv(res.multipv);

    // Returns [bestMoveUci, rootValue, nodes, tbhits, fromSyzygy, pvString, multiPvString]
    jobjectArray out = env->NewObjectArray(7, str_cls, nullptr);
    const std::string best_uci = (res.best_move != chess::Move::NO_MOVE)
                                     ? chess::uci::moveToUci(res.best_move)
                                     : "0000";
    env->SetObjectArrayElement(out, 0, env->NewStringUTF(best_uci.c_str()));
    env->SetObjectArrayElement(out, 1, env->NewStringUTF(std::to_string(res.root_value).c_str()));
    env->SetObjectArrayElement(out, 2, env->NewStringUTF(std::to_string(res.nodes).c_str()));
    env->SetObjectArrayElement(out, 3, env->NewStringUTF(std::to_string(res.tbhits).c_str()));
    env->SetObjectArrayElement(out, 4, env->NewStringUTF(res.from_syzygy ? "1" : "0"));
    env->SetObjectArrayElement(out, 5, env->NewStringUTF(pv_joined.c_str()));
    env->SetObjectArrayElement(out, 6, env->NewStringUTF(mpv_joined.c_str()));
    return out;
}

JNIEXPORT jobjectArray JNICALL
Java_com_lapis_chess_engine_LapisNative_nativeLegalMoves(
    JNIEnv* env,
    jclass,
    jstring fen) {
    chess::Board board;
    board.setFen(jstring_to_std(env, fen));
    chess::Movelist legal;
    chess::movegen::legalmoves(legal, board);

    jclass str_cls = env->FindClass("java/lang/String");
    jobjectArray out = env->NewObjectArray(static_cast<jsize>(legal.size()), str_cls, nullptr);
    for (jsize i = 0; i < static_cast<jsize>(legal.size()); ++i) {
        const std::string uci = chess::uci::moveToUci(legal[i]);
        env->SetObjectArrayElement(out, i, env->NewStringUTF(uci.c_str()));
    }
    return out;
}

JNIEXPORT jobjectArray JNICALL
Java_com_lapis_chess_engine_LapisNative_nativeApplyMove(
    JNIEnv* env,
    jclass,
    jstring fen,
    jstring uci_move) {
    chess::Board board;
    board.setFen(jstring_to_std(env, fen));
    const std::string uci = jstring_to_std(env, uci_move);
    const chess::Move m = chess::uci::uciToMove(board, uci);

    jclass str_cls = env->FindClass("java/lang/String");
    if (m == chess::Move::NO_MOVE) {
        return env->NewObjectArray(0, str_cls, nullptr);
    }

    const bool irreversible =
        (board.at<chess::PieceType>(m.from()) == chess::PieceType::PAWN) ||
        board.isCapture(m);
    board.makeMove(m);

    const auto [reason, result] = board.isGameOver();
    std::string status = "ONGOING";
    if (reason == chess::GameResultReason::CHECKMATE) status = "CHECKMATE";
    else if (reason == chess::GameResultReason::STALEMATE) status = "STALEMATE";
    else if (reason == chess::GameResultReason::INSUFFICIENT_MATERIAL) status = "INSUFFICIENT_MATERIAL";
    else if (reason == chess::GameResultReason::FIFTY_MOVE_RULE) status = "FIFTY_MOVE_RULE";
    else if (reason == chess::GameResultReason::THREEFOLD_REPETITION) status = "THREEFOLD_REPETITION";

    jobjectArray out = env->NewObjectArray(5, str_cls, nullptr);
    env->SetObjectArrayElement(out, 0, env->NewStringUTF(board.getFen().c_str()));
    env->SetObjectArrayElement(out, 1, env->NewStringUTF(status.c_str()));
    env->SetObjectArrayElement(out, 2, env->NewStringUTF(board.inCheck() ? "1" : "0"));
    env->SetObjectArrayElement(out, 3, env->NewStringUTF(irreversible ? "1" : "0"));
    env->SetObjectArrayElement(
        out, 4, env->NewStringUTF(std::to_string(static_cast<jlong>(board.hash())).c_str()));
    return out;
}

}  // extern "C"
