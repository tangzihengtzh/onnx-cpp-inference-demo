#include <stdio.h>
#include <stdlib.h>
#include <onnxruntime_c_api.h>

#include <stdio.h>
#include <stdint.h>

#include <string.h>

// 放在文件前面或 main 上方
static void print_binary_28x28(const float* x_norm, float mean, float std, float thr01) {
    // x_norm: 已归一化的输入 (v-mean)/std, 长度 28*28
    for (int r = 0; r < 28; ++r) {
        for (int c = 0; c < 28; ++c) {
            float v01 = x_norm[r * 28 + c] * std + mean; // 反归一化回 0..1
            if (v01 < 0.f) v01 = 0.f;
            if (v01 > 1.f) v01 = 1.f;
            putchar(v01 >= thr01 ? '1' : '0');
            printf(" ");
        }
        putchar('\n');
    }
}




#pragma pack(push,1)
typedef struct { uint16_t bfType; uint32_t bfSize; uint16_t r1, r2; uint32_t bfOffBits; } BMPFILEHEADER;
typedef struct {
    uint32_t biSize; int32_t biWidth; int32_t biHeight; uint16_t biPlanes; uint16_t biBitCount;
    uint32_t biCompression; uint32_t biSizeImage; int32_t biXPelsPerMeter; int32_t biYPelsPerMeter;
    uint32_t biClrUsed; uint32_t biClrImportant;
} BMPINFOHEADER;
typedef struct { uint8_t b, g, r, a; } RGBQUAD;
#pragma pack(pop)

// 将任意 8/24/32bpp BMP 读取为 28x28 的 [0,1] 灰度（不做缩放；要求原图就是 28x28）
static int load_bmp28x28_any(const char* filename, float* out01, int* out_should_invert_opt) {
    FILE* f = fopen(filename, "rb");
    if (!f) { perror("fopen bmp"); return 0; }

    BMPFILEHEADER fh; BMPINFOHEADER ih;
    if (fread(&fh, 1, sizeof(fh), f) != sizeof(fh) || fread(&ih, 1, sizeof(ih), f) != sizeof(ih)) { fclose(f); return 0; }
    if (fh.bfType != 0x4D42 || ih.biCompression != 0 || ih.biPlanes != 1) { fclose(f); return 0; }

    int w = ih.biWidth, h = ih.biHeight, top_down = 0;
    if (h < 0) { h = -h; top_down = 1; }
    if (w != 28 || h != 28) { fclose(f); fprintf(stderr, "Expect 28x28, got %dx%d\n", w, h); return 0; }

    int bpp = ih.biBitCount;
    if (!(bpp == 8 || bpp == 24 || bpp == 32)) { fclose(f); fprintf(stderr, "bpp=%d not supported\n", bpp); return 0; }

    // 读取调色板（8bpp）
    unsigned char palette_gray[256]; memset(palette_gray, 0, sizeof(palette_gray));
    if (bpp == 8) {
        uint32_t used = ih.biClrUsed ? ih.biClrUsed : 256;
        if (used > 256) used = 256;
        fseek(f, 14 + ih.biSize, SEEK_SET);
        for (uint32_t i = 0; i < used; i++) {
            RGBQUAD q; fread(&q, 1, sizeof(q), f);
            double y = 0.114 * q.b + 0.587 * q.g + 0.299 * q.r;
            if (y < 0) y = 0; if (y > 255) y = 255;
            palette_gray[i] = (unsigned char)(y + 0.5);
        }
        fseek(f, fh.bfOffBits, SEEK_SET);
    }
    else {
        fseek(f, fh.bfOffBits, SEEK_SET);
    }

    int bytespp = (bpp == 8 ? 1 : (bpp == 24 ? 3 : 4));
    int stride = ((w * bytespp + 3) / 4) * 4;
    unsigned char* row = (unsigned char*)malloc(stride);
    if (!row) { fclose(f); return 0; }

    double mean_luma = 0.0;
    for (int y = 0; y < h; ++y) {
        fread(row, 1, stride, f);
        int dst_y = top_down ? y : (h - 1 - y);
        for (int x = 0; x < w; ++x) {
            double yv;
            if (bpp == 8) {
                unsigned idx = row[x];
                yv = palette_gray[idx];
            }
            else if (bpp == 24) {
                unsigned char B = row[x * 3 + 0], G = row[x * 3 + 1], R = row[x * 3 + 2];
                yv = 0.114 * B + 0.587 * G + 0.299 * R;
            }
            else {
                unsigned char B = row[x * 4 + 0], G = row[x * 4 + 1], R = row[x * 4 + 2];
                yv = 0.114 * B + 0.587 * G + 0.299 * R;
            }
            unsigned char g = (unsigned char)(yv + 0.5);
            float v01 = g / 255.0f; // 0..1
            out01[dst_y * 28 + x] = v01;
            mean_luma += v01;
        }
    }
    free(row); fclose(f);

    if (out_should_invert_opt) {
        // 简单启发：背景应为黑(≈0)。若整体均值很高，推断是白底黑字 → 建议反相。
        *out_should_invert_opt = (mean_luma / (28.0 * 28.0) > 0.5) ? 1 : 0;
    }
    return 1;
}

// 将 [0,1] 转成已归一化 (v-mean)/std
static void normalize01_to_mnist(float* buf01, float* out_norm, float mean, float std) {
    for (int i = 0; i < 28 * 28; i++) {
        out_norm[i] = (buf01[i] - mean) / std;
    }
}



int main() {
    // 1. 获取 ONNX Runtime API
    const OrtApi* g_ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    OrtEnv* env;
    if (g_ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "tinycnn", &env) != NULL) {
        printf("Failed to create ORT env\n");
        return -1;
    }

    // 2. 创建 SessionOptions
    OrtSessionOptions* session_options;
    g_ort->CreateSessionOptions(&session_options);
    g_ort->SetIntraOpNumThreads(session_options, 1);
    //g_ort->SetGraphOptimizationLevel(session_options, ORT_ENABLE_ALL);
    g_ort->SetSessionGraphOptimizationLevel(session_options, ORT_ENABLE_ALL);


    // 3. 创建 Session（加载 tinycnn.onnx）
    const wchar_t* model_path = L"tinycnn.onnx";  // 确保文件和 exe 同目录
    OrtSession* session;
    if (g_ort->CreateSession(env, model_path, session_options, &session) != NULL) {
        printf("Failed to load ONNX model\n");
        return -1;
    }

    // 4. 获取输入信息
    size_t num_input_nodes;
    g_ort->SessionGetInputCount(session, &num_input_nodes);
    OrtAllocator* allocator;
    g_ort->GetAllocatorWithDefaultOptions(&allocator);

    char* input_name;
    g_ort->SessionGetInputName(session, 0, allocator, &input_name);
    printf("Input name: %s\n", input_name);

    // 输入维度 [1,1,28,28]
    int64_t input_shape[4] = { 1, 1, 28, 28 };
    size_t input_tensor_size = 1 * 1 * 28 * 28;
    float* input_data = (float*)malloc(sizeof(float) * input_tensor_size);
    //for (size_t i = 0; i < input_tensor_size; i++) {
    //    input_data[i] = 0.0f; // 示例：全 0 输入
    //}

    //const float MEAN = 0.1307f, STD = 0.3081f;
    //if (!load_bmp28x28_any("digit.bmp", input_data, MEAN, STD, /*invert=*/0)) {
    //    printf("Load bmp failed.\n");
    //    system("pause");
    //    return -1;
    //}

    const float MEAN = 0.1307f, STD = 0.3081f;
    float img01[28 * 28];          // 0..1 灰度
    int suggest_invert = 0;

    if (!load_bmp28x28_any("digit.bmp", img01, &suggest_invert)) {
        printf("Load bmp failed.\n");
        return -1;
    }

    // 若是白底黑字，先反相（MNIST 期望黑底白字）
    if (suggest_invert) {
        for (int i = 0; i < 28 * 28; i++) img01[i] = 1.0f - img01[i];
    }

    // 打印 01 二值图（阈值 0.5）
    printf("Binary view (thr=0.5):\n");
    for (int r = 0; r < 28; r++) {
        for (int c = 0; c < 28; c++) {
            float v = img01[r * 28 + c];
            putchar(v >= 0.5f ? 'o' : ' ');
            putchar(' ');
        }
        putchar('\n');
    }

    // 归一化到 (v-mean)/std，写入 input_data
    for (int i = 0; i < 28 * 28; i++) {
        input_data[i] = (img01[i] - MEAN) / STD;
    }



    // 5. 创建 OrtValue 输入张量
    OrtMemoryInfo* memory_info;
    g_ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory_info);

    OrtValue* input_tensor = NULL;
    g_ort->CreateTensorWithDataAsOrtValue(
        memory_info,
        input_data,
        sizeof(float) * input_tensor_size,
        input_shape,
        4,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        &input_tensor);

    int is_tensor;
    g_ort->IsTensor(input_tensor, &is_tensor);

    // 6. 准备输出
    char* output_name;
    g_ort->SessionGetOutputName(session, 0, allocator, &output_name);
    const char* input_names[] = { input_name };
    const char* output_names[] = { output_name };
    OrtValue* output_tensor = NULL;

    // 7. 推理
    if (g_ort->Run(session, NULL,
        input_names, (const OrtValue* const*)&input_tensor, 1,
        output_names, 1, &output_tensor) != NULL) {
        printf("Failed to run inference\n");
        return -1;
    }

    // 8. 读取输出 [1,10]
    float* output_data;
    g_ort->GetTensorMutableData(output_tensor, (void**)&output_data);

    printf("Output logits:\n");
    int max_id = 0;
    float max_val = output_data[0];
    for (int i = 0; i < 10; i++) {
        printf("  %d: %f\n", i, output_data[i]);
        if (output_data[i] > max_val) {
            max_val = output_data[i];
            max_id = i;
        }
    }
    printf("Predicted digit = %d\n", max_id);

    // 9. 释放资源
    g_ort->ReleaseValue(output_tensor);
    g_ort->ReleaseValue(input_tensor);
    g_ort->ReleaseMemoryInfo(memory_info);
    g_ort->AllocatorFree(allocator, input_name);
    g_ort->AllocatorFree(allocator, output_name);
    g_ort->ReleaseSession(session);
    g_ort->ReleaseSessionOptions(session_options);
    g_ort->ReleaseEnv(env);

    free(input_data);

    system("pause");

    return 0;
}
