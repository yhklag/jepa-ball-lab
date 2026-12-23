// 每个假想世界维护两个有符号匀速区间。反弹保留区间内部，穿过排除内部。
#pragma OPENCL FP_CONTRACT OFF
kernel void routes(global const float2* input, global const float* walls,
                   global float* output, int A, int K, int stride) {
    int id = get_global_id(0);
    int row = id/(A*K), a = id/K % A, k = id % K;
    input += row*(A+4);
    float2 p = input[0], v = input[1], goal = input[2];
    int start = (int)input[3].x, delay = 4*(a/(int)input[3].y);
    global const float* w = walls+11*(row*K+k);
    float2 lo = (float2)(w[7],w[9]), hi = (float2)(w[8],w[10]);
    int pattern = 0;
    float2 prev = (float2)(1e6f);
    float best = 1e6f;
    for (int i=0; i<32; ++i) {
        if(i == delay) v += input[4+a];
        float dt = v.x == 0 ? -1.f : (w[0]-p.x)/v.x;
        if (dt>0 && dt<=1) {
            float y = p.y+dt*v.y, t = start+i+dt;
            float shift = w[3]*(t-w[6]*(max(0.f,t-w[4])-max(0.f,t-w[5])));
            float lower = (y-w[2])/t, upper = (y-w[1])/t;
            if(y >= w[1]+shift && y <= w[2]+shift) {
                lo = max(lo,lower);
                hi = min(hi,upper);
                pattern |= 1<<(i/8);
                p.x = 2*w[0]-p.x;
                v.x = -v.x;
            } else {
                // 每个方向宽度 .033，远小于板长 / 80，最多剩一段。
                float2 middle = (float2)(-.0785f,.0785f);
                int2 above = middle > .5f*(lower+upper);
                lo = select(lo, max(lo,upper), above);
                hi = select(min(hi,lower), hi, above);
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
    }
    output[id*stride] = sqrt(best);
    output[id*stride+1] = (float)pattern;
    output[id*stride+2] = all(lo > hi) ? 1.f : 0.f;
}
