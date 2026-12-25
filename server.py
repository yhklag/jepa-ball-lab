"""小球实验室。只监听本机，训练线程和浏览器共享只读的进度快照。"""

import argparse
import errno
import json
import os
import threading
import traceback
import webbrowser
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"
RESULTS = {1: "latest.json", 2: "lesson2-latest.json", 3: "lesson3-latest.json",
           4: "lesson4-latest.json", 5: "lesson5-latest.json"}
DEMOS = {"/api/demo": "demo.json", "/api/plain": "plain.json",
         "/api/lesson2/demo": "lesson2.json", "/api/lesson3/demo": "lesson3.json",
         "/api/lesson4/demo": "lesson4.json", "/api/lesson5/demo": "lesson5.json",
         "/api/lesson6/demo": "lesson6.json", "/api/lesson7/demo": "lesson7.json",
         "/api/lesson8/demo": "lesson8.json", "/api/lesson9/demo": "lesson9.json",
         "/api/lesson10/demo": "lesson10.json", "/api/lesson11/demo": "lesson11.json",
         "/api/lesson12/demo": "lesson12.json", "/api/lesson13/demo": "lesson13.json",
         "/api/lesson14/demo": "lesson14.json", "/api/lesson15/demo": "lesson15.json",
         "/api/lesson16/demo": "lesson16.json", "/api/lesson17/demo": "lesson17.json",
         "/api/lesson18/demo": "lesson18.json", "/api/lesson19/demo": "lesson19.json",
         "/api/lesson20/demo": "lesson20.json", "/api/lesson21/demo": "lesson21.json",
         "/api/lesson22/demo": "lesson22.json", "/api/lesson23/demo": "lesson23.json",
         "/api/lesson24/demo": "lesson24.json", "/api/lesson25/demo": "lesson25.json",
         "/api/lesson26/demo": "lesson26.json", "/api/lesson27/demo": "lesson27.json",
         "/api/lesson28/demo": "lesson28.json", "/api/lesson29/demo": "lesson29.json",
         "/api/lesson30/demo": "lesson30.json", "/api/lesson31/demo": "lesson31.json",
         "/api/lesson32/demo": "lesson32.json", "/api/lesson33/demo": "lesson33.json",
         "/api/lesson34/demo": "lesson34.json", "/api/lesson35/demo": "lesson35.json",
         "/api/lesson36/demo": "lesson36.json", "/api/lesson37/demo": "lesson37.json",
         "/api/lesson38/demo": "lesson38.json", "/api/lesson39/demo": "lesson39.json",
         "/api/lesson40/demo": "lesson40.json", "/api/lesson41/demo": "lesson41.json",
         "/api/lesson42/demo": "lesson42.json", "/api/lesson43/demo": "lesson43.json",
         "/api/lesson44/demo": "lesson44.json", "/api/lesson45/demo": "lesson45.json",
         "/api/lesson46/demo": "lesson46.json", "/api/lesson47/demo": "lesson47.json",
         "/api/lesson48/demo": "lesson48.json", "/api/lesson49/demo": "lesson49.json",
         "/api/lesson50/demo": "lesson50.json", "/api/lesson51/demo": "lesson51.json",
         "/api/lesson52/demo": "lesson52.json",
         "/api/lesson53/demo": "lesson53.json", "/api/lesson54/demo": "lesson54.json",
         "/api/lesson55/demo": "lesson55.json", "/api/lesson56/demo": "lesson56.json",
         "/api/lesson57/demo": "lesson57.json", "/api/lesson58/demo": "lesson58.json",
         "/api/lesson59/demo": "lesson59.json", "/api/lesson60/demo": "lesson60.json",
         "/api/lesson61/demo": "lesson61.json", "/api/lesson62/demo": "lesson62.json",
         "/api/lesson63/demo": "lesson63.json", "/api/lesson64/demo": "lesson64.json",
         "/api/lesson65/demo": "lesson65.json", "/api/lesson66/demo": "lesson66.json",
         "/api/lesson67/demo": "lesson67.json", "/api/lesson68/demo": "lesson68.json",
         "/api/lesson69/demo": "lesson69.json", "/api/lesson70/demo": "lesson70.json",
         "/api/lesson71/demo": "lesson71.json",
         "/api/lesson72/demo": "lesson72.json",
         "/api/lesson73/demo": "lesson73.json",
         "/api/lesson74/demo": "lesson74.json",
         "/api/lesson75/demo": "lesson75.json"}
STATES = {"/api/state": 1, "/api/lesson2": 2, "/api/lesson3": 3, "/api/lesson4": 4,
          "/api/lesson5": 5}
PAGES = {"/lesson2": 2, "/lesson2.html": 2, "/lesson3": 3, "/lesson3.html": 3,
         "/lesson4": 4, "/lesson4.html": 4, "/lesson5": 5, "/lesson5.html": 5,
         "/lesson6": 6, "/lesson6.html": 6, "/lesson7": 7, "/lesson7.html": 7,
         "/lesson8": 8, "/lesson8.html": 8, "/lesson9": 9, "/lesson9.html": 9,
         "/lesson10": 10, "/lesson10.html": 10, "/lesson11": 11, "/lesson11.html": 11,
         "/lesson12": 12, "/lesson12.html": 12, "/lesson13": 13, "/lesson13.html": 13,
         "/lesson14": 14, "/lesson14.html": 14, "/lesson15": 15, "/lesson15.html": 15,
         "/lesson16": 16, "/lesson16.html": 16, "/lesson17": 17, "/lesson17.html": 17,
         "/lesson18": 18, "/lesson18.html": 18, "/lesson19": 19, "/lesson19.html": 19,
         "/lesson20": 20, "/lesson20.html": 20, "/lesson21": 21, "/lesson21.html": 21,
         "/lesson22": 22, "/lesson22.html": 22, "/lesson23": 23, "/lesson23.html": 23,
         "/lesson24": 24, "/lesson24.html": 24, "/lesson25": 25, "/lesson25.html": 25,
         "/lesson26": 26, "/lesson26.html": 26, "/lesson27": 27, "/lesson27.html": 27,
         "/lesson28": 28, "/lesson28.html": 28, "/lesson29": 29, "/lesson29.html": 29,
         "/lesson30": 30, "/lesson30.html": 30, "/lesson31": 31, "/lesson31.html": 31,
         "/lesson32": 32, "/lesson32.html": 32, "/lesson33": 33, "/lesson33.html": 33,
         "/lesson34": 34, "/lesson34.html": 34, "/lesson35": 35, "/lesson35.html": 35,
         "/lesson36": 36, "/lesson36.html": 36, "/lesson37": 37, "/lesson37.html": 37,
         "/lesson38": 38, "/lesson38.html": 38, "/lesson39": 39, "/lesson39.html": 39,
         "/lesson40": 40, "/lesson40.html": 40, "/lesson41": 41, "/lesson41.html": 41,
         "/lesson42": 42, "/lesson42.html": 42, "/lesson43": 43, "/lesson43.html": 43,
         "/lesson44": 44, "/lesson44.html": 44, "/lesson45": 45, "/lesson45.html": 45,
         "/lesson46": 46, "/lesson46.html": 46, "/lesson47": 47, "/lesson47.html": 47,
         "/lesson48": 48, "/lesson48.html": 48, "/lesson49": 49, "/lesson49.html": 49,
         "/lesson50": 50, "/lesson50.html": 50,
         "/lesson51": 51, "/lesson51.html": 51,
         "/lesson52": 52, "/lesson52.html": 52,
         "/lesson53": 53, "/lesson53.html": 53,
         "/lesson54": 54, "/lesson54.html": 54,
         "/lesson55": 55, "/lesson55.html": 55,
         "/lesson56": 56, "/lesson56.html": 56, "/lesson57": 57, "/lesson57.html": 57,
         "/lesson58": 58, "/lesson58.html": 58, "/lesson59": 59, "/lesson59.html": 59,
         "/lesson60": 60, "/lesson60.html": 60, "/lesson61": 61, "/lesson61.html": 61,
         "/lesson62": 62, "/lesson62.html": 62, "/lesson63": 63, "/lesson63.html": 63,
         "/lesson64": 64, "/lesson64.html": 64, "/lesson65": 65, "/lesson65.html": 65,
         "/lesson66": 66, "/lesson66.html": 66, "/lesson67": 67, "/lesson67.html": 67,
         "/lesson68": 68, "/lesson68.html": 68, "/lesson69": 69, "/lesson69.html": 69,
         "/lesson70": 70, "/lesson70.html": 70, "/lesson71": 71, "/lesson71.html": 71,
         "/lesson72": 72, "/lesson72.html": 72, "/lesson73": 73, "/lesson73.html": 73,
         "/lesson74": 74, "/lesson74.html": 74,
         "/lesson75": 75, "/lesson75.html": 75}
MODES = {"normal": 1, "plain": 1, "background": 2, "occlusion": 3, "counterfactual": 4,
         "planning": 5}


def load_run(name):
    path = ROOT / "runs" / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def mpc_fields(pairs, with_risk=False):
    fields = dict(pairs)
    keys = {"scene", "goal", "when", "direction", "strength"}
    if with_risk:
        keys.add("risk")
        risk = fields.get("risk")
        if type(risk) not in (int, float) or risk not in (0, 0.5, 1, 2):
            raise ValueError
    if len(pairs) != len(keys) or fields.keys() != keys:
        raise ValueError
    for key, choices in (("scene", range(4)), ("when", (1, 5, 9)), ("direction", range(8))):
        if type(fields[key]) is not int or fields[key] not in choices:
            raise ValueError
    goal, strength = fields["goal"], fields["strength"]
    if (not isinstance(goal, list) or len(goal) != 2
            or not all(type(v) in (int, float) and 3 <= v <= 29 for v in goal)
            or type(strength) not in (int, float) or not 0 <= strength <= 1.4):
        raise ValueError
    return fields


def ood_fields(pairs):
    fields = dict(pairs)
    if len(pairs) != 4 or fields.keys() != {"scene", "speed", "gravity", "onset"}:
        raise ValueError
    scene, onset = fields["scene"], fields["onset"]
    speed, gravity = fields["speed"], fields["gravity"]
    if (type(scene) is not int or not 1 <= scene <= 512
            or type(onset) is not int or onset not in (0, 4, 8)
            or type(gravity) not in (int, float) or not 0 <= gravity <= 0.3
            or (speed is not None and (type(speed) not in (int, float) or not 0.35 <= speed <= 2.8))):
        raise ValueError
    return fields


def adaptation_fields(pairs):
    fields = dict(pairs)
    if len(pairs) != 4 or fields.keys() != {"scene", "goal", "gravity", "onset"}:
        raise ValueError
    scene, onset = fields["scene"], fields["onset"]
    goal, gravity = fields["goal"], fields["gravity"]
    if (type(scene) is not int or not 1 <= scene <= 512
            or type(onset) is not int or onset not in (4, 5, 6, 8)
            or type(gravity) not in (int, float) or not 0 <= gravity <= 0.3):
        raise ValueError
    if goal is not None and (not isinstance(goal, list) or len(goal) != 2
                             or not all(type(v) in (int, float) and 3 <= v <= 29 for v in goal)):
        raise ValueError
    return fields


def continual_fields(pairs):
    fields = dict(pairs)
    seed = fields.get("seed")
    if len(pairs) != 1 or type(seed) is not int or not 1 <= seed <= 999999:
        raise ValueError
    return fields


def control_fields(pairs, with_budget=False, with_fault=False):
    fields = dict(pairs)
    keys = {"seed", "world", "goal"}
    if with_budget:
        keys.add("budget")
        budget = fields.get("budget")
        if type(budget) is not int or not 2 <= budget <= 5:
            raise ValueError
    if with_fault:
        keys.add("fault")
        fault = fields.get("fault")
        if type(fault) is not int or not 0 <= fault <= 3:
            raise ValueError
    if len(pairs) != len(keys) or fields.keys() != keys:
        raise ValueError
    seed, world, goal = fields["seed"], fields["world"], fields["goal"]
    if (type(seed) is not int or not 1 <= seed <= 999999
            or type(world) is not int or world < 0 or (with_budget and world > 4)
            or not isinstance(goal, list) or len(goal) != 2
            or not all(type(v) in (int, float) and 3 <= v <= 29 for v in goal)):
        raise ValueError
    return fields


class Lab(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"

    def __init__(self, port):
        super().__init__((HOST, port), Handler)
        self.address = f"{HOST}:{self.server_port}"
        self.lock = threading.Lock()
        self.mpc_lock = threading.Lock()
        self.stop = threading.Event()
        self.closing = False
        self.active = None
        self.states = {}
        for lesson, name in RESULTS.items():
            state = self.states[lesson] = dict(status="idle", error="", run=None)
            try:
                state["run"] = load_run(name)
            except (OSError, ValueError):
                state["error"] = "上次实验记录无法读取，可以重新训练。"
            if lesson in (2, 3, 4, 5) and state["run"] is None:
                try:
                    state["run"] = load_run(f"lesson{lesson}.json")
                except (OSError, ValueError):
                    state["error"] = f"无法读取第 {lesson} 课演示数据。"

    def publish(self, lesson, run):
        # 训练循环会继续修改原字典。磁盘和网页均使用这一次的独立快照。
        data = encode(run)
        path = ROOT / "runs" / RESULTS[lesson]
        path.parent.mkdir(exist_ok=True)
        temp = path.with_suffix(".json.tmp")
        temp.write_bytes(data)
        temp.replace(path)
        snapshot = json.loads(data)
        with self.lock:
            self.states[lesson]["run"] = snapshot

    def start_training(self, mode):
        with self.lock:
            if self.closing or self.active is not None:
                return False
            lesson = self.active = MODES[mode]
            self.stop.clear()
            self.states[lesson] = dict(status="training", error="", run=None)
            threading.Thread(target=self.worker, args=(lesson, mode), daemon=False).start()
            return True

    def worker(self, lesson, mode):
        def publish(run):
            self.publish(lesson, run)

        error = ""
        try:
            if lesson in (2, 3, 4, 5):
                if lesson == 2:
                    from lesson2 import train
                elif lesson == 3:
                    from lesson3 import train
                elif lesson == 4:
                    from lesson4 import train
                else:
                    from lesson5 import train

                if not self.stop.is_set():
                    train(publish, self.stop.is_set)
            else:
                from experiment import train

                if not self.stop.is_set():
                    train(mode, publish, self.stop.is_set)
        except Exception as exc:
            traceback.print_exc()
            error = f"{type(exc).__name__} · {exc}"
        with self.lock:
            status = "stopped" if self.stop.is_set() else "done"
            self.states[lesson].update(status="error" if error else status, error=error)
            self.active = None


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def log_message(self, *args):
        pass  # 进度轮询不刷屏，训练异常由 worker 打印。

    def reply(self, obj, status=200):
        html = isinstance(obj, bytes)
        data = obj if html else encode(obj)
        self.send_response(status)
        self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-JEPA-Ball-Lab", "1")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def local_request(self):
        address = self.server.address
        if (self.headers.get("Host") != address
                or self.headers.get("Origin") not in (None, "http://" + address)
                or self.headers.get("Sec-Fetch-Site") == "cross-site"):
            self.reply({"error": "只接受本机实验页的请求。"}, 403)
            return False
        return True

    def do_GET(self):
        if not self.local_request():
            return
        route = self.path.partition("?")[0]
        lab = self.server
        if route in STATES:
            with lab.lock:
                state = lab.states[STATES[route]].copy()
            self.reply(state)
        elif route in DEMOS:
            try:
                demo = load_run(DEMOS[route])
            except (OSError, ValueError):
                return self.reply({"error": "无法读取演示数据。"}, 500)
            self.reply(demo)
        elif route in ("/", "/index.html"):
            self.reply((ROOT / "index.html").read_bytes())
        elif route in PAGES:
            self.reply((ROOT / f"lesson{PAGES[route]}.html").read_bytes())
        else:
            self.reply({"error": "路径不存在。"}, 404)

    do_HEAD = do_GET

    def read_json(self, **options):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= 512 or self.headers.get_content_type() != "application/json":
            raise ValueError
        return json.loads(self.rfile.read(length), **options)

    def do_POST(self):
        if not self.local_request():
            return
        route = self.path.partition("?")[0]
        lab = self.server
        if route == "/api/lesson5/execute":
            from lesson5_world import execute

            def action_fields(pairs):
                fields = dict(pairs)
                if len(pairs) != 2 or fields.keys() != {"scene", "action"}:
                    raise ValueError
                if any(type(v) is not int or v < 0 for v in fields.values()):
                    raise ValueError
                return fields

            try:
                body = self.read_json(object_pairs_hook=action_fields)
                if not isinstance(body, dict):
                    raise ValueError
                result = execute(body["scene"], body["action"])
            except ValueError:
                return self.reply({"error": "请选择有效的开场和动作。"}, 400)
            return self.reply(result)
        if route in ("/api/lesson6/run", "/api/lesson7/run", "/api/lesson8/run",
                     "/api/lesson9/run", "/api/lesson10/run", "/api/lesson11/run",
                     "/api/lesson12/run", "/api/lesson13/run", "/api/lesson14/run",
                     "/api/lesson15/run", "/api/lesson16/run", "/api/lesson17/run", "/api/lesson18/run",
                     "/api/lesson19/run", "/api/lesson20/run", "/api/lesson21/run",
                     "/api/lesson22/run", "/api/lesson23/run", "/api/lesson24/run", "/api/lesson25/run",
                     "/api/lesson26/run", "/api/lesson27/run", "/api/lesson28/run", "/api/lesson29/run",
                     "/api/lesson30/run", "/api/lesson31/run", "/api/lesson32/run", "/api/lesson33/run",
                     "/api/lesson34/run", "/api/lesson35/run", "/api/lesson36/run", "/api/lesson37/run",
                     "/api/lesson38/run", "/api/lesson39/run", "/api/lesson40/run", "/api/lesson41/run",
                     "/api/lesson42/run", "/api/lesson43/run", "/api/lesson44/run",
                     "/api/lesson45/run", "/api/lesson46/run", "/api/lesson47/run",
                     "/api/lesson48/run", "/api/lesson49/run", "/api/lesson50/run",
                     "/api/lesson51/run", "/api/lesson52/run",
                     "/api/lesson53/run", "/api/lesson54/run",
                     "/api/lesson55/run", "/api/lesson56/run", "/api/lesson57/run", "/api/lesson58/run",
                     "/api/lesson59/run", "/api/lesson60/run", "/api/lesson61/run", "/api/lesson62/run",
                     "/api/lesson63/run", "/api/lesson64/run", "/api/lesson65/run",
                     "/api/lesson66/run", "/api/lesson67/run", "/api/lesson68/run",
                     "/api/lesson69/run", "/api/lesson70/run",
                     "/api/lesson71/run", "/api/lesson72/run",
                     "/api/lesson73/run", "/api/lesson74/run",
                     "/api/lesson75/run"):
            continual = {"/api/lesson10/run": 10, "/api/lesson11/run": 11,
                         "/api/lesson12/run": 12, "/api/lesson13/run": 13,
                         "/api/lesson14/run": 14, "/api/lesson15/run": 15,
                         "/api/lesson16/run": 16, "/api/lesson17/run": 17, "/api/lesson18/run": 18,
                         "/api/lesson19/run": 19, "/api/lesson20/run": 20,
                         "/api/lesson21/run": 21, "/api/lesson22/run": 22,
                         "/api/lesson23/run": 23, "/api/lesson24/run": 24, "/api/lesson25/run": 25,
                         "/api/lesson26/run": 26, "/api/lesson27/run": 27,
                         "/api/lesson28/run": 28, "/api/lesson29/run": 29,
                         "/api/lesson30/run": 30, "/api/lesson31/run": 31,
                         "/api/lesson32/run": 32, "/api/lesson33/run": 33,
                         "/api/lesson34/run": 34, "/api/lesson35/run": 35,
                         "/api/lesson36/run": 36, "/api/lesson37/run": 37,
                         "/api/lesson38/run": 38, "/api/lesson39/run": 39,
                         "/api/lesson40/run": 40, "/api/lesson41/run": 41,
                         "/api/lesson42/run": 42, "/api/lesson43/run": 43,
                         "/api/lesson44/run": 44, "/api/lesson45/run": 45,
                         "/api/lesson46/run": 46, "/api/lesson47/run": 47,
                         "/api/lesson48/run": 48, "/api/lesson49/run": 49,
                         "/api/lesson50/run": 50, "/api/lesson51/run": 51,
                         "/api/lesson52/run": 52, "/api/lesson53/run": 53,
                         "/api/lesson54/run": 54, "/api/lesson55/run": 55,
                         "/api/lesson56/run": 56, "/api/lesson57/run": 57, "/api/lesson58/run": 58,
                         "/api/lesson59/run": 59, "/api/lesson60/run": 60,
                         "/api/lesson61/run": 61, "/api/lesson62/run": 62, "/api/lesson63/run": 63,
                         "/api/lesson64/run": 64, "/api/lesson65/run": 65, "/api/lesson66/run": 66,
                         "/api/lesson67/run": 67, "/api/lesson68/run": 68,
                         "/api/lesson69/run": 69, "/api/lesson70/run": 70,
                         "/api/lesson71/run": 71, "/api/lesson72/run": 72,
                         "/api/lesson73/run": 73, "/api/lesson74/run": 74,
                         "/api/lesson75/run": 75}.get(route)
            control = continual in (36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75)
            adapt = route == "/api/lesson9/run"
            ood = route == "/api/lesson8/run"
            with_risk = route == "/api/lesson7/run"
            try:
                if control:
                    body = self.read_json(object_pairs_hook=lambda pairs: control_fields(
                        pairs, with_budget=continual == 39, with_fault=continual in (50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75)))
                elif continual:
                    body = self.read_json(object_pairs_hook=continual_fields)
                elif adapt:
                    body = self.read_json(object_pairs_hook=adaptation_fields)
                elif ood:
                    body = self.read_json(object_pairs_hook=ood_fields)
                else:
                    body = self.read_json(object_pairs_hook=lambda pairs: mpc_fields(pairs, with_risk))
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                if continual == 39:
                    return self.reply({"error": "请检查种子、环境、目标坐标（3 到 29）和推力预算（2 到 5 的整数）。"}, 400)
                if continual in (50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75):
                    return self.reply({"error": "请检查种子、环境、目标坐标（3 到 29）和第二推干扰（0 到 3 的整数）。"}, 400)
                if control:
                    return self.reply({"error": "请输入有效的种子、环境和目标坐标（3 到 29）。"}, 400)
                if continual:
                    return self.reply({"error": "请输入 1 到 999999 之间的整数种子。"}, 400)
                if adapt:
                    return self.reply({"error": "请选择有效的题号、目标、重力和生效时刻。"}, 400)
                if ood:
                    return self.reply({"error": "请选择有效的题号、速度、重力和生效时刻。"}, 400)
                if with_risk:
                    return self.reply({"error": "请选择有效的开场、目标、干扰参数和风险权重。"}, 400)
                return self.reply({"error": "请选择有效的开场、目标和干扰参数。"}, 400)
            if not lab.mpc_lock.acquire(blocking=False):
                return self.reply({"error": "正在模拟，请稍后重试。"}, 409)
            if continual:
                with lab.lock:
                    if lab.closing or lab.active is not None:
                        lab.mpc_lock.release()
                        return self.reply({"error": "正在训练或退出，请稍后重试。"}, 409)
                    lab.active = continual
            try:
                if continual in (40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75):
                    if body["world"] > 4:
                        return self.reply({"error": "请选择有效的环境。"}, 400)
                    if continual == 75:
                        from lesson75 import interactive as run_scene
                    elif continual == 74:
                        from lesson74 import interactive as run_scene
                    elif continual == 73:
                        from lesson73 import interactive as run_scene
                    elif continual == 72:
                        from lesson72 import interactive as run_scene
                    elif continual == 71:
                        from lesson71 import interactive as run_scene
                    elif continual == 70:
                        from lesson70 import interactive as run_scene
                    elif continual == 69:
                        from lesson69 import interactive as run_scene
                    elif continual == 68:
                        from lesson68 import interactive as run_scene
                    elif continual == 67:
                        from lesson67 import interactive as run_scene
                    elif continual == 66:
                        from lesson66 import interactive as run_scene
                    elif continual == 65:
                        from lesson65 import interactive as run_scene
                    elif continual == 64:
                        from lesson64 import interactive as run_scene
                    elif continual == 63:
                        from lesson63 import interactive as run_scene
                    elif continual == 62:
                        from lesson62 import interactive as run_scene
                    elif continual == 61:
                        from lesson61 import interactive as run_scene
                    elif continual == 60:
                        from lesson60 import interactive as run_scene
                    elif continual == 59:
                        from lesson59 import interactive as run_scene
                    elif continual == 58:
                        from lesson58 import interactive as run_scene
                    elif continual == 57:
                        from lesson57 import interactive as run_scene
                    elif continual == 56:
                        from lesson56 import interactive as run_scene
                    elif continual == 55:
                        from lesson55 import interactive as run_scene
                    elif continual == 54:
                        from lesson54 import interactive as run_scene
                    elif continual == 53:
                        from lesson53 import interactive as run_scene
                    elif continual == 52:
                        from lesson52 import run_experiment as run_scene
                    elif continual == 51:
                        from lesson51 import run_experiment as run_scene
                    elif continual == 50:
                        from lesson50 import run_experiment as run_scene
                    elif continual == 49:
                        from lesson49 import run_experiment as run_scene
                    elif continual == 48:
                        from lesson48 import run_experiment as run_scene
                    elif continual == 47:
                        from lesson47 import run_experiment as run_scene
                    elif continual == 46:
                        from lesson46 import run_experiment as run_scene
                    elif continual == 45:
                        from lesson45 import run_experiment as run_scene
                    elif continual == 44:
                        from lesson44 import run_experiment as run_scene
                    elif continual == 43:
                        from lesson43 import run_experiment as run_scene
                    elif continual == 42:
                        from lesson42 import run_experiment as run_scene
                    elif continual == 41:
                        from lesson41 import run_experiment as run_scene
                    else:
                        from lesson40 import run_experiment as run_scene
                elif continual == 39:
                    from lesson39 import run_experiment as run_scene
                elif continual == 38:
                    if body["world"] not in (0, 1):
                        return self.reply({"error": "请选择有效的环境。"}, 400)
                    from lesson38 import run_experiment as run_scene
                elif control:
                    from lesson36_world import WORLDS
                    if body["world"] >= len(WORLDS):
                        return self.reply({"error": "请选择有效的环境。"}, 400)
                    if continual == 37:
                        from lesson37 import run_experiment as run_scene
                    else:
                        from lesson36 import run_experiment as run_scene
                elif continual == 35:
                    from lesson35 import run_experiment as run_scene
                elif continual == 34:
                    from lesson34 import run_experiment as run_scene
                elif continual == 33:
                    from lesson33 import run_experiment as run_scene
                elif continual == 32:
                    from lesson32 import run_experiment as run_scene
                elif continual == 31:
                    from lesson31 import run_experiment as run_scene
                elif continual == 30:
                    from lesson30 import run_experiment as run_scene
                elif continual == 29:
                    from lesson29 import run_experiment as run_scene
                elif continual == 28:
                    from lesson28 import run_experiment as run_scene
                elif continual == 27:
                    from lesson27 import run_experiment as run_scene
                elif continual == 26:
                    from lesson26 import run_experiment as run_scene
                elif continual == 25:
                    from lesson25 import run_experiment as run_scene
                elif continual == 24:
                    from lesson24 import run_experiment as run_scene
                elif continual == 23:
                    from lesson23 import run_experiment as run_scene
                elif continual == 22:
                    from lesson22 import run_experiment as run_scene
                elif continual == 21:
                    from lesson21 import run_experiment as run_scene
                elif continual == 20:
                    from lesson20 import run_experiment as run_scene
                elif continual == 19:
                    from lesson19 import run_experiment as run_scene
                elif continual == 18:
                    from lesson18 import run_experiment as run_scene
                elif continual == 17:
                    from lesson17 import run_experiment as run_scene
                elif continual == 16:
                    from lesson16 import run_experiment as run_scene
                elif continual == 15:
                    from lesson15 import run_experiment as run_scene
                elif continual == 14:
                    from lesson14 import run_experiment as run_scene
                elif continual == 13:
                    from lesson13 import run_experiment as run_scene
                elif continual == 12:
                    from lesson12 import run_experiment as run_scene
                elif continual == 11:
                    from lesson11 import run_experiment as run_scene
                elif continual == 10:
                    from lesson10 import run_experiment as run_scene
                elif adapt:
                    from lesson9 import run_scene
                elif ood:
                    from lesson8 import run_scene
                elif with_risk:
                    from lesson7 import run_scene
                else:
                    from lesson6 import run_scene

                result = run_scene(**body)
            except (ImportError, OSError):
                return self.reply({"error": "实时模拟需要 PyTorch 和模型文件，仍可观看内置回放。"}, 503)
            except Exception:
                traceback.print_exc()
                return self.reply({"error": "模拟失败，请查看实验室窗口。"}, 500)
            finally:
                if continual:
                    with lab.lock:
                        lab.active = None
                lab.mpc_lock.release()
            return self.reply(result)
        if route == "/api/train":
            try:
                body = self.read_json()
                mode = body.get("mode") if isinstance(body, dict) else None
                if not isinstance(mode, str) or mode not in MODES:
                    raise ValueError
            except ValueError:
                return self.reply({"error": "请选择有效的训练方式。"}, 400)
            if not lab.start_training(mode):
                return self.reply({"error": "正在训练或退出，请稍后重试。"}, 409)
        elif route in ("/api/stop", "/api/quit"):
            # 防止一个页面的旧按钮误停另一课刚开始的训练。
            source = urlsplit(self.headers.get("Referer", "")).path
            lesson = PAGES.get(source, 1)
            with lab.lock:
                if source and lab.active not in (None, lesson):
                    return self.reply({"error": "另一课正在训练，请先在对应页面停止训练。"}, 409)
                if route == "/api/quit":
                    lab.closing = True
                lab.stop.set()
            if route == "/api/quit":
                self.reply({"ok": True})
                lab.shutdown()
                return
        else:
            return self.reply({"error": "路径不存在。"}, 404)
        self.reply({"ok": True})


def already_running(port):
    conn = HTTPConnection(HOST, port, timeout=0.6)
    try:
        conn.request("HEAD", "/")
        return conn.getresponse().getheader("X-JEPA-Ball-Lab") == "1"
    except (OSError, HTTPException):
        return False
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=17936)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("端口应在 0 到 65535 之间")

    for port in [*range(args.port, min(args.port + 16, 65536)), 0]:
        try:
            lab = Lab(port)
        except OSError as exc:
            if exc.errno not in (errno.EADDRINUSE, errno.EACCES) or not port:
                raise
            if not already_running(port):
                continue
            lab = None
        url = f"http://{HOST}:{lab.server_port if lab else port}/"
        print(f"JEPA 小球实验室  {url}", flush=True)
        if not args.no_browser:
            webbrowser.open_new_tab(url)
        if lab is None:
            return
        print("保留此窗口即可继续使用。按 Ctrl+C 停止实验室。", flush=True)
        with lab:
            try:
                lab.serve_forever(poll_interval=0.2)
            except KeyboardInterrupt:
                lab.stop.set()
        return


if __name__ == "__main__":
    main()
