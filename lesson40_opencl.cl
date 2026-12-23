// 一个工作项对应一组推力、延迟和时间假设，只在假想世界里读取反弹。
#pragma OPENCL FP_CONTRACT OFF
kernel void routes(global const float2* input, global const float* walls,
                   global float* output, int A, int K, int stride) {
    int id = get_global_id(0);
    int row = id/(A*K), a = id/K % A, k = id % K;
    input += row*(A+4);
    float2 p = input[0], v = input[1], goal = input[2];
    int start = (int)input[3].x, delay = 4*(a/(int)input[3].y);
    global const float* w = walls+7*(row*K+k);
    int pattern = 0;
    float2 prev = (float2)(1e6f);
    float best = 1e6f;
    int done = 0;
    for (int i=0; i<32; ++i) {
        if(i == delay) v += input[4+a];
        float dt = v.x == 0 ? -1.f : (w[0]-p.x)/v.x;
        if (dt>0 && dt<=1) {
            float y = p.y+dt*v.y, t = start+i+dt;
            float shift = w[3]*(t-w[6]*(max(0.f,t-w[4])-max(0.f,t-w[5])));
            if(y >= w[1]+shift && y <= w[2]+shift) {
                if(!done) pattern |= 1<<(i/8);
                p.x = 2*w[0]-p.x;
                v.x = -v.x;
            }
        }
        p += v;
        int2 left = p < 1.6f, right = p > 30.4f;
        p = select(p, 3.2f-p, left);
        p = select(p, 60.8f-p, right);
        v = select(v, -v, left | right);
        float2 e = p-goal;
        float d = e.x*e.x+e.y*e.y;
        best = min(best,max(max(prev.x,prev.y),d));
        prev = (float2)(prev.y,d);
        done |= (best<=9.f);
    }
    output[id*stride] = sqrt(best);
    output[id*stride+1] = (float)pattern;
}
