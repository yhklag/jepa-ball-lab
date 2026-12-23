// 第三十九课。每个工作项推演一种几何假设下的当前动作和六种后续策略。
#pragma OPENCL FP_CONTRACT OFF
float run(float2* pos, float2* speed, float2 goal, global const float* wall, int start,
          float2* tail, int* bounced) {
    float2 p = *pos, v = *speed;
    float2 d = *tail;
    float best = 1e6f;
    for (int t=0; t<16; ++t) {
        float earliest = 2.f;
        float2 reflected = p, velocity = v;
        for (int i=0; i<2; ++i) {
            global const float* w = wall+5*i;
            if (w[1] > w[2]) continue;
            float s = w[3], dx = w[0]-p.x+s*(p.y-16.f), dv = v.x-s*v.y;
            if (dv == 0) continue;
            float dt = dx/dv;
            float y = p.y+dt*v.y, shift = w[4]*(start+t+dt);
            if (dt > 0 && dt <= 1 && dt < earliest && y >= w[1]+shift && y <= w[2]+shift) {
                float f = 2.f/(1.f+s*s);
                reflected = (float2)(s == 0 ? 2*w[0]-p.x : p.x+f*dx, p.y-s*(f*dx));
                velocity = (float2)(s == 0 ? -v.x : v.x-f*dv, v.y+s*(f*dv));
                earliest = dt;
                *bounced = 1;
            }
        }
        v = velocity;
        p = reflected + v;
        int2 left = p < 1.6f, right = p > 30.4f;
        p = select(p, 3.2f-p, left);
        p = select(p, 60.8f-p, right);
        v = select(v, -v, left | right);
        float2 e = p-goal;
        float distance2 = e.x*e.x + e.y*e.y;
        best = min(best, max(max(d.x,d.y), distance2));
        d = (float2)(d.y, distance2);
    }
    *pos = p;
    *speed = v;
    *tail = d;
    float r = sqrt(best);
    return (r > 2.8f ? 1.f : 0.f) + .04f*min(r,20.f);
}

kernel void routes(global const float2* input, global const float* walls,
                   global float* output, int A, int K, int stride) {
    int id = get_global_id(0);
    int row = id/(A*K), a = id/K % A, k = id % K;
    input += row*(A+9);
    float2 p = input[0], v = input[1] + input[9+a], goal = input[2];
    int start = (int)input[8].x;
    global const float* wall = walls+10*(row*K+k);
    float2 tail = (float2)(1e6f);
    int event = 0;
    output += id*stride;
    output[0] = run(&p, &v, goal, wall, start, &tail, &event);
    output[1] = (float)event;
    for(int i=0; i<stride-2; ++i) {
        float2 q = p, d = tail, push = i == 5 ? (float2)(0.f) : (input[3+i]-p)/15.f-v;
        float2 speed = v + push/max(1.f, sqrt(push.x*push.x+push.y*push.y)/1.4f);
        output[2+i] = run(&q, &speed, goal, wall, start+16, &d, &event);
    }
}
