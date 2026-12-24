"""Windows 上可选的 AMD OpenCL 规划后端。独立运行，不修改显示驱动或系统配置。"""
import ctypes as c
from pathlib import Path

import torch


def driver():
    import winreg
    root = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root) as adapters:
        for i in range(winreg.QueryInfoKey(adapters)[0]):
            key = winreg.EnumKey(adapters, i)
            if not key.isdigit():
                continue
            with winreg.OpenKey(adapters, key) as entry:
                try:
                    path = winreg.QueryValueEx(entry, "OpenCLDriverName")[0]
                    if Path(path).name.lower() == "amdocl64.dll":
                        return c.WinDLL(path), winreg.QueryValueEx(entry, "DriverDesc")[0]
                except FileNotFoundError:
                    continue
    raise RuntimeError("没有找到 AMD OpenCL 设备")


def check(status):
    if status:
        raise RuntimeError(f"OpenCL 返回 {status}")


P = c.c_void_p


class Planner:
    source = Path(__file__).with_suffix(".cl")
    channels = 7

    def __init__(self):
        cl, name = driver()
        self.cl = cl
        platform, gpu = P(), P()
        check(cl.clGetPlatformIDs(1, c.byref(platform), None))
        check(cl.clGetDeviceIDs(platform, c.c_ulonglong(4), 1, c.byref(gpu), None))
        model = c.create_string_buffer(256)
        check(cl.clGetDeviceInfo(gpu, 0x102b, c.sizeof(model), model, None))
        self.device = name+" / "+model.value.decode()+" · OpenCL 推演，CPU 视觉与计分"
        status = c.c_int()
        def create(func, *args):
            func.restype = P
            result = func(*args, c.byref(status))
            check(status.value)
            return P(result)
        self.ctx = create(cl.clCreateContext, None, 1, c.byref(gpu), None, None)
        self.queue = create(cl.clCreateCommandQueue, self.ctx, gpu, c.c_ulonglong(0))
        source = c.c_char_p(self.source.read_bytes())
        self.program = create(cl.clCreateProgramWithSource, self.ctx, 1, c.byref(source), None)
        err = cl.clBuildProgram(self.program, 1, c.byref(gpu), b"-cl-std=CL1.2", None, None)
        if err:
            log = c.create_string_buffer(4096)
            cl.clGetProgramBuildInfo(self.program, gpu, 0x1183, c.sizeof(log), log, None)
            raise RuntimeError(log.value.decode(errors="replace"))
        self.kernel = create(cl.clCreateKernel, self.program, b"routes")
        self.create = create

    def __call__(self, position, velocity, goal, aims, actions, walls, lookahead, *, channels=None):
        cl = self.cl
        features = torch.cat([position[:, None], velocity[:, None], goal[:, None], aims, actions], 1)
        n, a, _ = actions.shape
        k = walls.shape[1]
        depth = (channels or self.channels) if lookahead else 2
        result = torch.empty(n, a, k, depth)
        tensors = [features.contiguous(), walls.contiguous(), result]
        buffers = []
        try:
            for i, t in enumerate(tensors):
                assert t.device.type == "cpu" and t.dtype == torch.float32
                # READ_ONLY | COPY_HOST_PTR 用于输入，WRITE_ONLY 用于输出。
                buffers.append(self.create(cl.clCreateBuffer, self.ctx, c.c_ulonglong(36 if i<2 else 2),
                                           c.c_size_t(t.nbytes), P(t.data_ptr()) if i<2 else None))
            args = buffers+[c.c_int(a), c.c_int(k), c.c_int(depth)]
            for i, arg in enumerate(args):
                check(cl.clSetKernelArg(self.kernel, i, c.sizeof(arg), c.byref(arg)))
            size = c.c_size_t(n*a*k)
            check(cl.clEnqueueNDRangeKernel(self.queue, self.kernel, 1, None, c.byref(size), None, 0, None, None))
            check(cl.clEnqueueReadBuffer(self.queue, buffers[-1], 1, c.c_size_t(0), c.c_size_t(result.nbytes),
                                         P(result.data_ptr()), 0, None, None))
        finally:
            for buf in buffers:
                cl.clReleaseMemObject(buf)
        return result

    def close(self):
        self.cl.clReleaseKernel(self.kernel)
        self.cl.clReleaseProgram(self.program)
        self.cl.clReleaseCommandQueue(self.queue)
        self.cl.clReleaseContext(self.ctx)
