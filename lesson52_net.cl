// 第52课。沿用 Planner 的 OpenCL 队列。输入前三对为头部，后面是行优先的左矩阵。
// 每个线程求一个点积。第一遍生成神经网络隐层，第二遍汇总各输出头的加权正规方程。
#pragma OPENCL FP_CONTRACT OFF
kernel void routes(global const float* input, global const float* right,
                   global float* output, int rows, int cols, int stride) {
    int id = get_global_id(0), r = id / cols, c = id % cols;
    int width = (int)input[0];
    global const float* left = input + 6 + r*width;
    float sum = 0.f;
    for (int i=0; i<width; ++i) sum += left[i]*right[i*cols+c];
    output[id] = input[1] > 0.f ? tanh(sum) : sum;
}
