#include <jni.h>
#include <string>
#include <vector>
#include <thread>
#include <cstring>
#include <cstdlib>
#include "llama.h"

// Global state to hold the model and its context
static llama_model *model = nullptr;
static llama_context *ctx = nullptr;
static bool is_running_inference = false;

// Sampling and thinking globals (must be declared before use)
static float g_temp = 0.8f;
static float g_top_p = 0.95f;
static float g_min_p = 0.05f;
static int   g_top_k = 40;
static bool  g_thinking_enabled = true; // controls instruction injection and think-tag passthrough
// No rolling chat history or transcript maintained here to keep native layer simple

// ===== Compatibility layer for existing Kotlin externals in InferNative.kt =====

static void send_generation_with_event(JNIEnv *env, jobject callback_obj, const char *text, jint event) {
    if (!callback_obj) return;
    jclass callback_class = env->GetObjectClass(callback_obj);
    if (!callback_class) return;
    jmethodID on_generation = env->GetMethodID(callback_class, "onGeneration", "(Ljava/lang/String;I)V");
    if (on_generation) {
        jstring jtext = env->NewStringUTF(text ? text : "");
        env->CallVoidMethod(callback_obj, on_generation, jtext, event);
        env->DeleteLocalRef(jtext);
    }
    env->DeleteLocalRef(callback_class);
}

struct ProgressCtx { JNIEnv *env; jobject callback; jmethodID on_progress; };

static bool progress_cb(float progress, void *user_data) {
    auto *pc = reinterpret_cast<ProgressCtx *>(user_data);
    if (!pc || !pc->callback) return true;
    jfloat p = progress;
    pc->env->CallVoidMethod(pc->callback, pc->on_progress, p);
    return true; // continue loading
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_dilivva_inferkt_InferNativeKt_init(JNIEnv *env, jclass) {
    // No opaque pointer is needed anymore; return a non-zero handle
    return 1;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_dilivva_inferkt_InferNativeKt_loadModel(JNIEnv *env,
                                                 jclass,
                                                 jlong /*inference_ptr*/,
                                                 jstring path,
                                                 jint numberOfGpu,
                                                 jboolean useMmap,
                                                 jboolean useMlock,
                                                 jobject callback) {
    const char *model_path = env->GetStringUTFChars(path, nullptr);

    if (ctx) { llama_free(ctx); ctx = nullptr; }
    if (model) { llama_model_free(model); model = nullptr; }

    llama_backend_init();

    ProgressCtx pc{};
    pc.env = env;
    pc.callback = callback;
    jclass cb_cls = env->GetObjectClass(callback);
    pc.on_progress = cb_cls ? env->GetMethodID(cb_cls, "onProgressCallback", "(F)V") : nullptr;
    if (cb_cls) env->DeleteLocalRef(cb_cls);

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = numberOfGpu;
    model_params.use_mmap = useMmap;
    model_params.use_mlock = useMlock;
    model_params.progress_callback = progress_cb;
    model_params.progress_callback_user_data = &pc;

    model = llama_model_load_from_file(model_path, model_params);
    env->ReleaseStringUTFChars(path, model_path);
    if (model == nullptr) {
        return false;
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 2048;
    ctx_params.n_threads = (int) std::thread::hardware_concurrency();
    ctx_params.n_threads_batch = (int) std::thread::hardware_concurrency();
    ctx = llama_init_from_model(model, ctx_params);
    if (ctx == nullptr) {
        llama_model_free(model);
        model = nullptr;
        return false;
    }
    return true;
}

extern "C" JNIEXPORT void JNICALL
Java_com_dilivva_inferkt_InferNativeKt_setSamplingParams(JNIEnv *, jclass, jlong /*inference_ptr*/, jfloat temp, jfloat topP, jfloat minP, jint topK) {
    g_temp = temp; g_top_p = topP; g_min_p = minP; g_top_k = topK;
}

extern "C" JNIEXPORT void JNICALL
Java_com_dilivva_inferkt_InferNativeKt_setGlobalThinkingMode(JNIEnv *, jclass, jboolean enabled) {
    g_thinking_enabled = enabled;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_dilivva_inferkt_InferNativeKt_setContextParams(JNIEnv *, jclass, jlong /*inference_ptr*/, jint /*context_window*/, jint /*batch*/, jint numberOfThreads) {
    if (!ctx) return false;
    int nt = numberOfThreads > 0 ? numberOfThreads : (int) std::thread::hardware_concurrency();
    llama_set_n_threads(ctx, nt, nt);
    return true;
}

static void run_generation_with_callback_ex(JNIEnv *env, const char *prompt, int max_tokens, jobject callback, bool skip_until_assistant) {
    send_generation_with_event(env, callback, "", 0); // Loading

    if (ctx == nullptr || model == nullptr) {
        send_generation_with_event(env, callback, "", 4); // DECODE_ERROR as model not ready
        send_generation_with_event(env, callback, "", 5);
        return;
    }

    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    // Start a fresh sequence using the public memory API
    llama_memory_clear(llama_get_memory(ctx), false);

    std::vector<llama_token> tokens_list;
    tokens_list.resize(2048);
    // Parse special tokens so chat template markers become special IDs (e.g., <|im_start|>, <|im_end|>)
    int n_tokens = llama_tokenize(vocab, prompt, (int) strlen(prompt), tokens_list.data(), (int) tokens_list.size(), true, true);
    if (n_tokens < 0) {
        send_generation_with_event(env, callback, "", 2); // TOKENIZE_ERROR
        send_generation_with_event(env, callback, "", 5);
        return;
    }
    tokens_list.resize(n_tokens);

    if (llama_decode(ctx, llama_batch_get_one(tokens_list.data(), n_tokens)) != 0) {
        send_generation_with_event(env, callback, "", 4); // DECODE_ERROR
        send_generation_with_event(env, callback, "", 5);
        return;
    }

    // Build a simple sampler chain honoring temperature/top-p/top-k when possible
    struct llama_sampler_chain_params sp = llama_sampler_chain_default_params();
    struct llama_sampler * chain = llama_sampler_chain_init(sp);
    if (g_top_k > 0) llama_sampler_chain_add(chain, llama_sampler_init_top_k(g_top_k));
    if (g_top_p > 0.0f && g_top_p < 1.0f) llama_sampler_chain_add(chain, llama_sampler_init_top_p(g_top_p, 1));
    if (g_min_p > 0.0f && g_min_p < 1.0f) llama_sampler_chain_add(chain, llama_sampler_init_min_p(g_min_p, 1));
    if (g_temp > 0.0f) llama_sampler_chain_add(chain, llama_sampler_init_temp(g_temp));
    // end with greedy/dist to pick a token
    llama_sampler_chain_add(chain, llama_sampler_init_greedy());

    int produced = 0;
    std::string pending;
    pending.reserve(1024);

    // Stop sequences aligned with ChatML and common chat templates
    const char *stops[] = {
        "<|im_end|>",
        "<|eot_id|>",
        "<|eom_id|>",
        "<|endoftext|>",
        "<|end|>",
        "<|im_start|>user"
    };
    const size_t n_stops = sizeof(stops) / sizeof(stops[0]);
    size_t max_stop_len = 0;
    for (size_t i = 0; i < n_stops; ++i) {
        size_t len = strlen(stops[i]);
        if (len > max_stop_len) max_stop_len = len;
    }
    std::string stream_buf;
    stream_buf.reserve(2048);

    // Sentinels that commonly denote the start of assistant output across templates
    // We will drop any text until we encounter one of these when skip_until_assistant == true
    const char *sentinels[] = {
        "\nassistant\n",     // smollm-style header
        "assistant\n",       // at BOM
        "<|assistant|>",      // chatml / phi3-like
        "Assistant:",         // vicuna/openchat-like
        "[|assistant|]",      // exaone
        "<start_of_turn>model", // gemma uses 'model' for assistant
        "<start_of_turn>assistant"
    };
    const size_t sentinel_count = sizeof(sentinels) / sizeof(sentinels[0]);
    while (produced < max_tokens && is_running_inference) {
        const llama_token new_token_id = llama_sampler_sample(chain, ctx, -1);
        if (llama_vocab_is_eog(vocab, new_token_id)) {
            break;
        }
        char buf[512];
        // Do not render special/control tokens in user-visible output
        const int32_t n = llama_token_to_piece(vocab, new_token_id, buf, (int32_t) sizeof(buf) - 1, 0, false);
        if (n > 0) {
            buf[n] = '\0';
            if (skip_until_assistant) {
                pending.append(buf, (size_t) n);
                // look for any sentinel
                size_t cut = std::string::npos;
                for (size_t i = 0; i < sentinel_count; ++i) {
                    size_t pos = pending.find(sentinels[i]);
                    if (pos != std::string::npos) {
                        size_t end = pos + strlen(sentinels[i]);
                        if (cut == std::string::npos || end > cut) cut = end;
                    }
                }
                if (cut != std::string::npos) {
                    // emit the remainder after the sentinel and stop skipping
                    std::string_view remainder(pending.data() + cut, pending.size() - cut);
                    if (!remainder.empty()) {
                        // After we've found assistant, start routing through the stop-filtering buffer
                        stream_buf.append(remainder.data(), remainder.size());
                        // try stop detection immediately in case remainder already contains a stop
                        size_t stop_pos = std::string::npos;
                        for (size_t i = 0; i < n_stops; ++i) {
                            size_t p = stream_buf.find(stops[i]);
                            if (p != std::string::npos && (stop_pos == std::string::npos || p < stop_pos)) stop_pos = p;
                        }
                        if (stop_pos != std::string::npos) {
                            if (stop_pos > 0) {
                                std::string to_emit = stream_buf.substr(0, stop_pos);
                                if (!to_emit.empty()) {
                                    send_generation_with_event(env, callback, to_emit.c_str(), 1);
                                }
                            }
                            // early stop
                            llama_sampler_free(chain);
                            send_generation_with_event(env, callback, "", 5);
                            return;
                        }
                        // no stop yet, flush safe part leaving tail for partial matches
                        if (stream_buf.size() > max_stop_len) {
                            size_t safe = stream_buf.size() - max_stop_len;
                            if (safe > 0) {
                                std::string to_emit = stream_buf.substr(0, safe);
                                send_generation_with_event(env, callback, to_emit.c_str(), 1);
                                stream_buf.erase(0, safe);
                            }
                        }
                    }
                    pending.clear();
                    skip_until_assistant = false;
                } else if (pending.size() > 4096) {
                    // avoid unbounded growth; keep the last 1KB
                    pending.erase(0, pending.size() - 1024);
                }
            } else {
                // Append to buffer and check for stop sequences
                stream_buf.append(buf, (size_t) n);
                size_t stop_pos = std::string::npos;
                for (size_t i = 0; i < n_stops; ++i) {
                    size_t p = stream_buf.find(stops[i]);
                    if (p != std::string::npos && (stop_pos == std::string::npos || p < stop_pos)) stop_pos = p;
                }
                if (stop_pos != std::string::npos) {
                    if (stop_pos > 0) {
                        std::string to_emit = stream_buf.substr(0, stop_pos);
                        if (!to_emit.empty()) {
                            send_generation_with_event(env, callback, to_emit.c_str(), 1);
                        }
                    }
                    // clear buffer to avoid double-flush and end generation cleanly
                    stream_buf.clear();
                    break;
                }
                // flush safe portion leaving tail to catch partial stop tokens across boundaries
                if (stream_buf.size() > max_stop_len) {
                    size_t safe = stream_buf.size() - max_stop_len;
                    if (safe > 0) {
                        std::string to_emit = stream_buf.substr(0, safe);
                        send_generation_with_event(env, callback, to_emit.c_str(), 1);
                        stream_buf.erase(0, safe);
                    }
                }
            }
        }
        tokens_list.push_back(new_token_id);
        if (llama_decode(ctx, llama_batch_get_one(&tokens_list.back(), 1)) != 0) {
            send_generation_with_event(env, callback, "", 4); // DECODE_ERROR
            break;
        }
        llama_sampler_accept(chain, new_token_id);
        produced++;
    }

    llama_sampler_free(chain);
    // Flush any remaining buffered text (that does not contain stops)
    if (!stream_buf.empty()) {
        send_generation_with_event(env, callback, stream_buf.c_str(), 1);
        stream_buf.clear();
    }
    send_generation_with_event(env, callback, "", 5); // GENERATED
}

static void run_generation_with_callback(JNIEnv *env, const char *prompt, int max_tokens, jobject callback) {
    run_generation_with_callback_ex(env, prompt, max_tokens, callback, /*skip_until_assistant=*/false);
}

// Use model-provided chat template to construct a proper conversation prompt (single-turn)
static void run_chat_with_callback(JNIEnv *env, const char *user_prompt, int max_tokens, jobject callback) {
    send_generation_with_event(env, callback, "", 0); // Loading

    if (ctx == nullptr || model == nullptr) {
        send_generation_with_event(env, callback, "", 4); // DECODE_ERROR as model not ready
        send_generation_with_event(env, callback, "", 5);
        return;
    }

    const char *tmpl = llama_model_chat_template(model, nullptr);
    if (tmpl == nullptr) {
        // Fallback to raw generation if no chat template is available
        run_generation_with_callback_ex(env, user_prompt, max_tokens, callback, /*skip_until_assistant=*/true);
        return;
    }

    // Build a single-turn chat with add_assistant token to start assistant generation
    llama_chat_message msgs[1] = { { "user", user_prompt } };
    std::vector<char> formatted((size_t) llama_n_ctx(ctx));
    int new_len = llama_chat_apply_template(tmpl, msgs, 1, /*add_ass=*/true, formatted.data(), (int) formatted.size());
    if (new_len < 0) {
        // If templating fails, fallback to raw prompt
        run_generation_with_callback_ex(env, user_prompt, max_tokens, callback, /*skip_until_assistant=*/true);
        return;
    }
    if ((size_t) new_len > formatted.size()) {
        formatted.resize((size_t) new_len);
        new_len = llama_chat_apply_template(tmpl, msgs, 1, /*add_ass=*/true, formatted.data(), (int) formatted.size());
        if (new_len < 0) {
            run_generation_with_callback_ex(env, user_prompt, max_tokens, callback, /*skip_until_assistant=*/true);
            return;
        }
    }

    std::string prompt(formatted.data(), (size_t) new_len);
    // We used the chat template; generation should already be positioned at assistant.
    run_generation_with_callback_ex(env, prompt.c_str(), max_tokens, callback, /*skip_until_assistant=*/false);
}

extern "C" JNIEXPORT void JNICALL
Java_com_dilivva_inferkt_InferNativeKt_completion(JNIEnv *env, jclass, jlong /*inference_ptr*/, jstring prompt, jint max_generation_count, jobject callback) {
    is_running_inference = true;
    const char *c_prompt = env->GetStringUTFChars(prompt, nullptr);
    run_generation_with_callback(env, c_prompt, max_generation_count, callback);
    env->ReleaseStringUTFChars(prompt, c_prompt);
    is_running_inference = false;
}

extern "C" JNIEXPORT void JNICALL
Java_com_dilivva_inferkt_InferNativeKt_chat(JNIEnv *env, jclass, jlong /*inference_ptr*/, jstring prompt, jint max_generation_count, jobject callback) {
    is_running_inference = true;
    const char *c_prompt = env->GetStringUTFChars(prompt, nullptr);
    run_chat_with_callback(env, c_prompt, max_generation_count, callback);
    env->ReleaseStringUTFChars(prompt, c_prompt);
    is_running_inference = false;
}

extern "C" JNIEXPORT void JNICALL
Java_com_dilivva_inferkt_InferNativeKt_cancelGeneration(JNIEnv *, jclass, jlong /*inference_ptr*/) {
    is_running_inference = false;
}

extern "C" JNIEXPORT void JNICALL
Java_com_dilivva_inferkt_InferNativeKt_cleanUp(JNIEnv *, jclass, jlong /*inference_ptr*/) {
    if (ctx) { llama_free(ctx); ctx = nullptr; }
    if (model) { llama_model_free(model); model = nullptr; }
    llama_backend_free();
}

extern "C" JNIEXPORT jobject JNICALL
Java_com_dilivva_inferkt_InferNativeKt_getModelDetails(JNIEnv *env, jclass, jstring /*path*/) {
    jclass modelDetails = env->FindClass("com/dilivva/inferkt/ModelDetails");
    if (!modelDetails) return nullptr;
    jmethodID ctor = env->GetMethodID(modelDetails, "<init>", "(ILjava/lang/String;Ljava/lang/String;Ljava/lang/String;)V");
    if (!ctor) { env->DeleteLocalRef(modelDetails); return nullptr; }
    jint version = 0;
    jstring arch = env->NewStringUTF("unknown");
    jstring name = env->NewStringUTF("unknown");
    jstring ctx_len = env->NewStringUTF("0");
    jobject obj = env->NewObject(modelDetails, ctor, version, arch, name, ctx_len);
    env->DeleteLocalRef(arch);
    env->DeleteLocalRef(name);
    env->DeleteLocalRef(ctx_len);
    env->DeleteLocalRef(modelDetails);
    return obj;
}