#include <jni.h>
#include <string>
#include <algorithm>
#include <thread>
#include <cstdio>
#include <cstdarg>
#include <ctime>
#include <chrono>
#include <sys/stat.h>
#include <android/log.h>
#include "whisper.h"

// One transcription runs at a time (guarded in Java). Each line is flushed so it survives a crash or kill.
static FILE *g_log = nullptr;
static void diag(const char *fmt, ...) {
    char line[1024];
    va_list args;
    va_start(args, fmt);
    vsnprintf(line, sizeof(line), fmt, args);
    va_end(args);
    __android_log_print(ANDROID_LOG_INFO, "LRCWhisper", "%s", line);
    if (g_log) {
        char ts[16];
        const time_t now = time(nullptr);
        struct tm tm_now {};
        localtime_r(&now, &tm_now);
        strftime(ts, sizeof(ts), "%H:%M:%S", &tm_now);
        fprintf(g_log, "%s native: %s\n", ts, line);
        fflush(g_log);
    }
}
static void whisper_log(enum ggml_log_level, const char *text, void *) {
    std::string line(text ? text : "");
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
    if (!line.empty()) diag("%s", line.c_str());
}
static bool on_encoder_begin(struct whisper_context *, struct whisper_state *, void *) {
    diag("encoder: mulai jendela audio");
    return true;
}
static void on_logits(struct whisper_context *, struct whisper_state *, const whisper_token_data *,
                      int n_tokens, float *, void *) {
    if (n_tokens == 0) diag("decoder: percobaan decode baru");
    else if (n_tokens % 50 == 0) diag("decoder: %d token", n_tokens);
}
static void on_segment(struct whisper_context *, struct whisper_state *state, int n_new, void *) {
    diag("decoder: +%d segmen, total %d", n_new, whisper_full_n_segments_from_state(state));
}

struct ProgressBridge {
    JNIEnv *env;
    jobject listener;
    jmethodID method;
    int last;
};
static void whisper_progress(struct whisper_context *, struct whisper_state *, int progress, void * user_data) {
    ProgressBridge *bridge = static_cast<ProgressBridge *>(user_data);
    if (!bridge || !bridge->listener || !bridge->method) return;
    int mapped = 15 + (progress * 85 / 100);
    if (mapped < bridge->last) mapped = bridge->last;
    if (mapped == bridge->last) { diag("progress whisper=%d%%", progress); return; }
    diag("progress whisper=%d%%", progress);
    bridge->last = mapped;
    jstring stage = bridge->env->NewStringUTF("Mengenali suara");
    bridge->env->CallVoidMethod(bridge->listener, bridge->method, mapped, stage);
    bridge->env->DeleteLocalRef(stage);
    if (bridge->env->ExceptionCheck()) bridge->env->ExceptionClear();
}

static std::string escape_json(const char *s) {
    std::string out;
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; ++p) {
        switch (*p) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: if (*p >= 0x20) out += (char)*p;
        }
    }
    return out;
}

// NewStringUTF expects Modified UTF-8 and aborts on emoji or split characters from Whisper,
// so results go back as raw bytes and Java decodes them.
static jbyteArray to_bytes(JNIEnv *env, const std::string &s) {
    jbyteArray out = env->NewByteArray((jsize) s.size());
    if (out) env->SetByteArrayRegion(out, 0, (jsize) s.size(), reinterpret_cast<const jbyte *>(s.data()));
    return out;
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_abhiyan_lrcmaker_OfflineWhisper_transcribeNative(
        JNIEnv *env, jclass, jstring model_path, jfloatArray audio, jstring language, jstring mode, jobject listener, jstring log_path) {
    const char *log_file = env->GetStringUTFChars(log_path, nullptr);
    g_log = log_file ? fopen(log_file, "a") : nullptr;
    if (log_file) env->ReleaseStringUTFChars(log_path, log_file);
    whisper_log_set(whisper_log, nullptr);
#ifdef __OPTIMIZE__
    diag("build native: dioptimasi");
#else
    diag("build native: TANPA optimasi (-O0)");
#endif
    const char *path = env->GetStringUTFChars(model_path, nullptr);
    const char *lang = language ? env->GetStringUTFChars(language, nullptr) : nullptr;
    const char *mode_text = mode ? env->GetStringUTFChars(mode, nullptr) : nullptr;
    jsize n = env->GetArrayLength(audio);
    jfloat *samples = env->GetFloatArrayElements(audio, nullptr);
    if (!path || !samples || n <= 0) {
        if (path) env->ReleaseStringUTFChars(model_path, path);
        if (lang) env->ReleaseStringUTFChars(language, lang);
        if (mode_text) env->ReleaseStringUTFChars(mode, mode_text);
        { diag("error: %s", "{\"error\":\"Audio kosong atau model tidak tersedia\"}"); if (g_log) fclose(g_log); g_log = nullptr; return to_bytes(env, "{\"error\":\"Audio kosong atau model tidak tersedia\"}"); }
    }

    struct stat model_stat {};
    if (stat(path, &model_stat) != 0 || model_stat.st_size <= 0) {
        __android_log_print(ANDROID_LOG_ERROR, "LRCWhisper", "Model file missing/unreadable: %s", path);
        env->ReleaseFloatArrayElements(audio, samples, JNI_ABORT);
        env->ReleaseStringUTFChars(model_path, path);
        if (lang) env->ReleaseStringUTFChars(language, lang);
        if (mode_text) env->ReleaseStringUTFChars(mode, mode_text);
        { diag("error: %s", "{\"error\":\"File model tidak ditemukan atau tidak bisa dibaca. Periksa unduhan model Turbo.\"}"); if (g_log) fclose(g_log); g_log = nullptr; return to_bytes(env, "{\"error\":\"File model tidak ditemukan atau tidak bisa dibaca. Periksa unduhan model Turbo.\"}"); }
    }
    __android_log_print(ANDROID_LOG_INFO, "LRCWhisper", "Loading model: %s (%lld bytes)", path, (long long) model_stat.st_size);
    FILE *probe = fopen(path, "rb");
    char magic[4] = {0, 0, 0, 0};
    size_t magic_read = probe ? fread(magic, 1, sizeof(magic), probe) : 0;
    if (probe) fclose(probe);
    __android_log_print(ANDROID_LOG_INFO, "LRCWhisper", "Model header bytes read: %zu", magic_read);

    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    whisper_context *ctx = whisper_init_from_file_with_params(path, cp);
    std::string result;
    if (!ctx) {
        __android_log_print(ANDROID_LOG_ERROR, "LRCWhisper", "whisper_init_from_file failed; file size=%lld, header=%02x %02x %02x %02x",
            (long long) model_stat.st_size, (unsigned char)magic[0], (unsigned char)magic[1], (unsigned char)magic[2], (unsigned char)magic[3]);
        result = "{\"error\":\"Model Turbo ditemukan tetapi gagal dimuat oleh engine. Restart aplikasi; jika tetap gagal, file model mungkin rusak atau RAM tidak cukup.\"}";
    } else {
        whisper_full_params p = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
        p.n_threads = std::max(2, std::min(6, (int) std::thread::hardware_concurrency()));
        p.translate = false;
        p.no_context = false;
        p.print_progress = false;
        p.print_realtime = false;
        p.print_timestamps = false;
        p.print_special = false;
        p.suppress_blank = true;
        p.temperature = 0.0f;
        p.token_timestamps = false;
        ProgressBridge progress{env, listener, nullptr, -1};
        if (listener) {
            jclass cls = env->GetObjectClass(listener);
            progress.method = env->GetMethodID(cls, "onProgress", "(ILjava/lang/String;)V");
            env->DeleteLocalRef(cls);
            p.progress_callback = whisper_progress;
            p.progress_callback_user_data = &progress;
        }
        p.language = (lang && std::string(lang) != "auto" && std::string(lang) != "") ? lang : "auto";
        if (mode_text && std::string(mode_text) == "song") p.initial_prompt = "Transcribe the sung lyrics. Write only words that are clearly audible, preserve the original language, punctuation, repeated chorus lines, and natural line breaks. Do not describe music or sound effects.";
        if (listener && progress.method) {
            jstring stage = env->NewStringUTF("Mulai analisis AI");
            env->CallVoidMethod(listener, progress.method, 15, stage);
            env->DeleteLocalRef(stage);
            if (env->ExceptionCheck()) env->ExceptionClear();
        }
        p.encoder_begin_callback = on_encoder_begin;
        p.logits_filter_callback = on_logits;
        p.new_segment_callback = on_segment;
        diag("whisper_full mulai: samples=%d (%.1f dtk) thread=%d core=%u bahasa=%s",
             (int) n, n / 16000.0, p.n_threads, std::thread::hardware_concurrency(), p.language);
        diag("%s", whisper_print_system_info());
        const auto started = std::chrono::steady_clock::now();
        const int rc = whisper_full(ctx, p, samples, n);
        diag("whisper_full selesai: rc=%d, %.1f dtk, segmen=%d", rc,
             std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(),
             whisper_full_n_segments(ctx));
        whisper_print_timings(ctx);
        if (rc != 0) {
            result = "{\"error\":\"Transkripsi gagal diproses\"}";
        } else {
            const int count = whisper_full_n_segments(ctx);
            result = "{\"segments\":[";
            for (int i = 0; i < count; ++i) {
                if (i) result += ",";
                const int64_t start = whisper_full_get_segment_t0(ctx, i) * 10;
                const char *txt = whisper_full_get_segment_text(ctx, i);
                result += "{\"start\":" + std::to_string(start / 1000.0) +
                          ",\"text\":\"" + escape_json(txt) + "\"}";
            }
            result += "]}";
        }
        whisper_free(ctx);
    }
    env->ReleaseFloatArrayElements(audio, samples, JNI_ABORT);
    env->ReleaseStringUTFChars(model_path, path);
    if (lang) env->ReleaseStringUTFChars(language, lang);
    if (mode_text) env->ReleaseStringUTFChars(mode, mode_text);
    if (g_log) fclose(g_log);
    g_log = nullptr;
    return to_bytes(env, result);
}
