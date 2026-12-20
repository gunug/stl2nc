"""stl2nc: STL (e.g. a stamp from Stamp 3D Studio) -> CNC carving G-code (.nc) with a live preview
of the carved result."""
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("QT_API", "pyside6")


def _log_crash(kind, value, tb):
    """Windowed exe has no console: write the traceback next to the exe / script."""
    base = os.path.dirname(sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__))
    with open(os.path.join(base, "stl2nc_error.log"), "a", encoding="utf-8") as fh:
        fh.write("".join(traceback.format_exception(kind, value, tb)) + "\n")
    sys.__excepthook__(kind, value, tb)


sys.excepthook = _log_crash

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QScrollArea, QSlider,
                               QSplitter, QVBoxLayout, QWidget)
import pyvista as pv
from pyvistaqt import QtInteractor

import stl2nc_core as core

pv.global_theme.allow_empty_mesh = True

STOCK_TOP = np.array([222, 190, 140])     # uncut stock surface
STOCK_DEEP = np.array([150, 105, 60])     # deepest cut
STOCK_SIDE = np.array([120, 85, 50])
LEFT_COL = np.array([225, 60, 60])        # 덜 깎인 부분: the tool cannot reach the model there
OVER_COL = np.array([60, 130, 235])       # 더 깎인 부분: cut into the model (negative allowance)
CUT_COL = "#ffd400"                       # cutting moves
MOVE_COL = "#40c8ff"                      # moves above the stock
MODEL_COL = "#6aa0ff"
MAX_VIEW_PTS = 400_000

DEFAULTS = dict(tool_dia=1.0, v_angle=30.0, tip_dia=0.2, allowance=0.0, feed_travel=1000.0, feed_cut=300.0, feed_plunge=100.0, spindle=12000,
                step_down=0.3, safe_z=3.0, stepover=40.0)


# ---------------------------------------------------------------- 3D view (same controls as Stamp 3D Studio)

def _setup_lights(plotter):
    plotter.remove_all_lights()
    plotter.add_light(pv.Light(position=(0.35, 0.5, 1.0), focal_point=(0, 0, 0),
                               light_type="scene light", intensity=0.75))
    plotter.add_light(pv.Light(position=(-0.6, -0.3, 0.4), focal_point=(0, 0, 0),
                               light_type="scene light", intensity=0.2))
    plotter.add_light(pv.Light(light_type="headlight", intensity=0.35))


class RotateGizmo:
    """Three rings around the model (red = X, green = Y, blue = Z). Dragging a ring turns the model
    about that axis only; dragging elsewhere turns it about the screen axes. Right drag / wheel /
    middle drag keep zoom and pan. The camera goes round the model the other way."""
    AXES = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    COLORS = ("#e04040", "#40c040", "#4080ff")
    N = 128

    def __init__(self, plotter):
        import vtk
        self.vtk, self.plotter = vtk, plotter
        self.iren = plotter.iren.interactor
        self.style = vtk.vtkInteractorStyleTrackballCamera()
        self.iren.SetInteractorStyle(self.style)
        self.center, self.radius = np.zeros(3), 1.0
        self.rings, self.actors = [None] * 3, []
        self.picker = vtk.vtkCellPicker()
        self.picker.SetTolerance(0.006)
        self.picker.PickFromListOn()
        self.mode, self.hover, self.xy = None, None, (0, 0)
        self.style.AddObserver("LeftButtonPressEvent", self._press)
        self.style.AddObserver("LeftButtonReleaseEvent", self._release)
        self.style.AddObserver("MouseMoveEvent", self._move)

    def fit(self, lo, hi):
        lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
        self.center, self.radius = (lo + hi) / 2, 0.55 * float(np.linalg.norm(hi - lo))
        t = np.linspace(0, 2 * np.pi, self.N, endpoint=False)
        cs, sn = np.cos(t) * self.radius, np.sin(t) * self.radius
        z0 = np.zeros_like(t)
        lines = np.concatenate([[self.N + 1], np.arange(self.N), [0]])
        for i, pts in enumerate(((z0, cs, sn), (sn, z0, cs), (cs, sn, z0))):
            ring = pv.PolyData(np.column_stack(pts) + self.center, lines=lines)
            if len(self.actors) <= i:
                self.rings[i] = ring
                a = self.plotter.add_mesh(ring, color=self.COLORS[i], line_width=4, render_lines_as_tubes=True,
                                          lighting=False, opacity=0.8, reset_camera=False)
                a.SetPickable(True)
                self.actors.append(a)
                self.picker.AddPickList(a)
            else:
                self.rings[i].copy_from(ring)

    def _ren(self):
        return self.style.GetCurrentRenderer() or self.plotter.renderer

    def _display(self, ren, p):
        c = self.vtk.vtkCoordinate()
        c.SetCoordinateSystemToWorld()
        c.SetValue(*p)
        return np.array(c.GetComputedDoubleDisplayValue(ren)[:2])

    def _pick(self, x, y):
        if not self.actors or not self.picker.Pick(x, y, 0, self._ren()):
            return None
        a = self.picker.GetActor()
        return self.actors.index(a) if a in self.actors else None

    def _highlight(self, i):
        if i == self.hover:
            return
        self.hover = i
        for k, a in enumerate(self.actors):
            a.GetProperty().SetLineWidth(7 if k == i else 4)
            a.GetProperty().SetOpacity(1.0 if k == i else 0.8)
        self.iren.Render()

    def _turn(self, ren, turns, about):
        cam = ren.GetActiveCamera()
        t = self.vtk.vtkTransform()
        t.Translate(*about)
        for axis, deg in turns:
            t.RotateWXYZ(-deg, *axis)
        t.Translate(*(-np.asarray(about)))
        cam.SetPosition(t.TransformPoint(cam.GetPosition()))
        cam.SetFocalPoint(t.TransformPoint(cam.GetFocalPoint()))
        cam.SetViewUp(t.TransformVector(cam.GetViewUp()))
        ren.ResetCameraClippingRange()

    def _press(self, obj, ev):
        x, y = self.iren.GetEventPosition()
        self.xy = (x, y)
        i = self._pick(x, y)
        if i is None:
            self.mode = "free"
            return
        ren = self._ren()
        cam = ren.GetActiveCamera()
        axis = np.array(self.AXES[i], dtype=np.float64)
        to_cam = np.array(cam.GetPosition()) - self.center
        to_cam /= np.linalg.norm(to_cam)
        facing = float(axis @ to_cam)
        self.mode = ("ring", i, facing)
        if abs(facing) < 0.3:
            P = np.array(self.picker.GetPickPosition())
            side = 1.0 if (P - self.center) @ to_cam >= 0 else -1.0
            tw = np.cross(axis, to_cam) * side
            a = self._display(ren, self.center)
            b = self._display(ren, self.center + tw * self.radius)
            d = b - a
            ln = max(np.linalg.norm(d), 1e-6)
            self.mode = ("edge", i, d / ln, ln)

    def _release(self, obj, ev):
        self.mode = None

    def _move(self, obj, ev):
        x, y = self.iren.GetEventPosition()
        if self.mode is None:
            self._highlight(self._pick(x, y))
            self.style.OnMouseMove()
            return
        dx, dy = x - self.xy[0], y - self.xy[1]
        px, py = self.xy
        self.xy = (x, y)
        ren = self._ren()
        if self.mode == "free":
            cam = ren.GetActiveCamera()
            k = 180.0 / max(min(ren.GetSize()), 1)
            fp, pos = np.array(cam.GetFocalPoint()), np.array(cam.GetPosition())
            up = np.array(cam.GetViewUp())
            right = np.cross(fp - pos, up)
            right /= np.linalg.norm(right)
            up = np.cross(right, fp - pos)
            up /= np.linalg.norm(up)
            self._turn(ren, [(up, dx * k), (right, -dy * k)], fp)
        elif self.mode[0] == "ring":
            _, i, facing = self.mode
            c = self._display(ren, self.center)
            a0 = np.arctan2(py - c[1], px - c[0])
            a1 = np.arctan2(y - c[1], x - c[0])
            d = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
            self._turn(ren, [(self.AXES[i], np.degrees(d) * np.sign(facing))], self.center)
        else:
            _, i, dirn, px_per_rad = self.mode
            self._turn(ren, [(self.AXES[i], np.degrees((dx * dirn[0] + dy * dirn[1]) / px_per_rad))], self.center)
        self.iren.Render()


# ---------------------------------------------------------------- widgets

class Slider(QWidget):
    """Slider + spin box bound to one float value."""
    changed = Signal(float)

    def __init__(self, lo, hi, step, value, decimals=2, suffix=""):
        super().__init__()
        self.step = step
        self.s = QSlider(Qt.Horizontal)
        self.s.setRange(round(lo / step), round(hi / step))
        self.b = QDoubleSpinBox()
        self.b.setRange(lo, hi)
        self.b.setSingleStep(step)
        self.b.setDecimals(decimals)
        self.b.setSuffix(suffix)
        self.b.setFixedWidth(124)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.s, 1)
        lay.addWidget(self.b)
        self.s.valueChanged.connect(lambda i: self.b.setValue(i * self.step))
        self.b.valueChanged.connect(self._on_box)
        self.setValue(value)

    def _on_box(self, v):
        self.s.blockSignals(True)
        self.s.setValue(round(v / self.step))
        self.s.blockSignals(False)
        self.changed.emit(v)

    def value(self):
        return self.b.value()

    def setValue(self, v, quiet=False):
        if quiet:
            self.b.blockSignals(True)
        self.b.setValue(v)
        self.s.blockSignals(True)
        self.s.setValue(round(v / self.step))
        self.s.blockSignals(False)
        if quiet:
            self.b.blockSignals(False)


def _combo(items, tip=None):
    c = QComboBox()
    c.addItems(items)
    if tip:
        c.setToolTip(tip)
    return c


class Bridge(QObject):
    done = Signal(int, object)   # generation, Plan or exception


def _fmt_min(m):
    if m < 1:
        return f"{m * 60:.0f}초"
    h, mm = divmod(int(round(m)), 60)
    return f"{h}시간 {mm}분" if h else f"{mm}분"


# ---------------------------------------------------------------- main window

class Main(QMainWindow):
    def __init__(self, path=None):
        super().__init__()
        self.setWindowTitle("stl2nc")
        self.resize(1500, 900)
        self.setAcceptDrops(True)
        self.path = None
        self.cam = None
        self.plan = None
        self.gen = 0
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.bridge = Bridge()
        self.bridge.done.connect(self._on_done)
        self.timer = QTimer(self, singleShot=True, interval=150)
        self.timer.timeout.connect(self._run)
        self._actors = {}
        self._build_ui()
        if path:
            self.open_stl(path)

    # --- ui
    def _build_ui(self):
        tb = self.addToolBar("main")
        for text, fn in (("STL 열기", self.ask_open), ("NC 저장", self.save_nc),
                         ("화면 맞춤", self.reset_view), ("초기화", self.reset_all)):
            a = QAction(text, self)
            a.triggered.connect(fn)
            tb.addAction(a)

        self.plotter = QtInteractor(self)
        self.plotter.set_background("#2b2b2b")
        self.plotter.add_axes()
        _setup_lights(self.plotter)
        self.gizmo = RotateGizmo(self.plotter)
        self.hint = self.plotter.add_text("STL 파일을 열거나 창에 끌어다 놓으세요", position="upper_left",
                                          font_size=11, color="#cccccc")

        panel = QWidget()
        pl = QVBoxLayout(panel)
        pl.addWidget(self._group_tool())
        pl.addWidget(self._group_speed())
        pl.addWidget(self._group_depth())
        pl.addWidget(self._group_path())
        pl.addWidget(self._group_view())
        self._tool_changed()
        pl.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(440)

        root = QSplitter()
        root.setChildrenCollapsible(False)
        root.addWidget(self.plotter.interactor)
        root.addWidget(scroll)
        root.setSizes([1060, 440])
        self.setCentralWidget(root)
        self.status = self.statusBar()

    def _form(self, title):
        g = QGroupBox(title)
        return g, QFormLayout(g)

    def _watch(self, *widgets, stage="path"):
        for w in widgets:
            if isinstance(w, Slider):
                w.changed.connect(lambda *_: self.schedule(stage))
            elif isinstance(w, QComboBox):
                w.currentIndexChanged.connect(lambda *_: self.schedule(stage))

    def _group_tool(self):
        g, f = self._form("공구")
        self.tool_type = _combo(["평 엔드밀 (Flat)", "볼 엔드밀 (Ball)", "V비트 (V-bit)"])
        self.v_angle = Slider(5, 120, 1, DEFAULTS["v_angle"], 0, " °")
        self.v_angle.setToolTip("V비트 끝 각도 (양쪽 날 사이 각도). 작을수록 뾰족하고 좁은 틈에 깊이 들어갑니다")
        self.tip_dia = Slider(0.0, 2.0, 0.01, DEFAULTS["tip_dia"], 2, " mm")
        self.tip_dia.setToolTip("V비트 끝의 평평한 부분 지름. 뾰족하면 0")
        self.tool_dia = Slider(0.1, 12.7, 0.005, DEFAULTS["tool_dia"], 3, " mm")
        self.tool_dia.setToolTip("엔드밀 지름. 이보다 좁은 틈은 깎이지 않습니다 (빨간색으로 표시)")
        self.allowance = Slider(-0.5, 0.5, 0.01, DEFAULTS["allowance"], 2, " mm")
        self.allowance.setToolTip("옆벽에 남기는 여유.\n"
                                  "+ : 벽 바깥에 이만큼 재료를 더 남김 (황삭 후 마무리용)\n"
                                  "0 : 모델 안쪽으로 절대 파고들지 않음 (기본)\n"
                                  "- : 벽을 이만큼 안쪽으로 더 깎음 (덜 깎인 곳을 줄일 때, 파란색으로 표시)\n"
                                  "윗면·바닥면 높이는 그대로입니다")
        self._watch(self.tool_type, self.tool_dia, self.allowance, self.v_angle, self.tip_dia)
        self.tool_type.currentIndexChanged.connect(self._tool_changed)
        self.tool_form = f
        self.dia_label = QLabel("엔드밀 크기 (지름)")
        f.addRow("종류", self.tool_type)
        f.addRow(self.dia_label, self.tool_dia)
        f.addRow("V비트 각도", self.v_angle)
        f.addRow("V비트 끝 지름", self.tip_dia)
        f.addRow("측면 가공 여유", self.allowance)
        self._tool_changed()
        return g

    def _tool_changed(self, *_):
        v = self.tool_type.currentIndex() == 2
        self.tool_form.setRowVisible(self.v_angle, v)
        self.tool_form.setRowVisible(self.tip_dia, v)
        self.dia_label.setText("몸통 지름" if v else "엔드밀 크기 (지름)")
        self.tool_dia.setToolTip("V비트 날이 가장 넓어지는 지름 (보통 생크 지름)" if v else
                                 "엔드밀 지름. 이보다 좁은 틈은 깎이지 않습니다 (빨간색으로 표시)")
        if hasattr(self, "stepover"):
            self.stepover.setToolTip("옆 줄과의 간격, V비트 끝 지름 대비. 100% 이하면 바닥이 평평합니다" if v else
                                     "옆 줄과의 간격, 엔드밀 지름 대비")

    def _group_speed(self):
        g, f = self._form("속도")
        self.feed_travel = Slider(50, 6000, 10, DEFAULTS["feed_travel"], 0, " mm/min")
        self.feed_cut = Slider(10, 3000, 10, DEFAULTS["feed_cut"], 0, " mm/min")
        self.feed_plunge = Slider(10, 1500, 10, DEFAULTS["feed_plunge"], 0, " mm/min")
        self.spindle = Slider(0, 30000, 500, DEFAULTS["spindle"], 0, " rpm")
        self.feed_travel.setToolTip("재료 위 안전 높이에서 다음 위치로 옮겨 갈 때 속도 (G1)")
        self.feed_cut.setToolTip("재료를 깎으며 움직일 때 속도")
        self.feed_plunge.setToolTip("재료 속으로 내려갈 때 속도")
        self.spindle.setToolTip("스핀들 회전수 (S, M3). 0 이면 M3/M5 를 넣지 않습니다")
        self._watch(self.feed_travel, self.feed_cut, self.feed_plunge, self.spindle, stage="feed")
        f.addRow("이송속도", self.feed_travel)
        f.addRow("조각속도", self.feed_cut)
        f.addRow("진입속도", self.feed_plunge)
        f.addRow("스핀들", self.spindle)
        return g

    def _group_depth(self):
        g, f = self._form("깊이")
        self.step_down = Slider(0.02, 5, 0.01, DEFAULTS["step_down"], 2, " mm")
        self.step_down.setToolTip("한 번에 파 내려가는 깊이. 최대 깊이까지 여러 번 나눠 팝니다")
        self.max_depth = Slider(0.1, 50, 0.05, 1.5, 2, " mm")
        self.max_depth.setToolTip("재료 윗면에서 이 깊이까지만 팝니다. STL 을 열면 도안 높이(바닥판 윗면까지)로 맞춰집니다")
        self.safe_z = Slider(0.5, 30, 0.5, DEFAULTS["safe_z"], 1, " mm")
        self.safe_z.setToolTip("재료 윗면(Z0) 위로 띄워 옮겨 다니는 높이")
        self._watch(self.step_down, self.max_depth, self.safe_z)
        f.addRow("1회 조각 깊이", self.step_down)
        f.addRow("최대 가공 깊이", self.max_depth)
        f.addRow("안전 높이", self.safe_z)
        return g

    def _group_path(self):
        g, f = self._form("경로")
        self.stepover = Slider(5, 200, 1, DEFAULTS["stepover"], 0, " %")
        self.stepover.setToolTip("옆 줄과의 간격, 엔드밀 지름 대비")
        self.direction = _combo(["X 방향 (가로)", "Y 방향 (세로)"])
        self.origin = _combo(["왼쪽 아래", "가운데"], "X0 Y0 위치. Z0 은 항상 재료 윗면")
        self.quality = _combo(["빠름", "보통", "정밀"], "계산 격자의 촘촘함. 정밀할수록 느립니다")
        self.quality.setCurrentIndex(1)
        self._watch(self.stepover, self.direction, self.origin, self.quality)
        f.addRow("스텝오버", self.stepover)
        f.addRow("가공 방향", self.direction)
        f.addRow("원점 (X0 Y0)", self.origin)
        f.addRow("계산 정밀도", self.quality)
        return g

    def _group_view(self):
        g = QGroupBox("보기")
        lay = QVBoxLayout(g)
        self.show_path = QCheckBox("공구 경로 (노랑 = 깎기, 하늘 = 이동)")
        self.show_model = QCheckBox("원본 모델 겹쳐 보기")
        self.show_left = QCheckBox("덜 깎인 부분 빨강, 더 깎인 부분 파랑")
        self.show_left.setChecked(True)
        for w in (self.show_path, self.show_model, self.show_left):
            w.toggled.connect(lambda *_: self._redraw())
            lay.addWidget(w)
        note = QLabel("미리보기 = 이 G-code 로 깎았을 때 남는 모양. 빨간색은 엔드밀이 들어가지 못해 "
                      "모델보다 0.1 mm 넘게 높게 남는 곳 (좁은 틈, 경사벽 계단), 파란색은 "
                      "측면 가공 여유를 - 로 두어 모델 안쪽까지 깎인 곳입니다.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#999")
        lay.addWidget(note)
        return g

    # --- params
    def params(self):
        return core.CamParams(
            tool_dia=self.tool_dia.value(), allowance=self.allowance.value(), tool_type=("flat", "ball", "vbit")[self.tool_type.currentIndex()],
            v_angle=self.v_angle.value(), tip_dia=self.tip_dia.value(),
            feed_travel=self.feed_travel.value(), feed_cut=self.feed_cut.value(),
            feed_plunge=self.feed_plunge.value(), step_down=self.step_down.value(),
            max_depth=self.max_depth.value(), stepover=self.stepover.value() / 100, safe_z=self.safe_z.value(),
            spindle=int(self.spindle.value()), direction="y" if self.direction.currentIndex() == 1 else "x",
            origin="center" if self.origin.currentIndex() == 1 else "lower_left",
            quality=("fast", "normal", "fine")[self.quality.currentIndex()])

    def reset_all(self):
        if QMessageBox.question(self, "초기화", "모든 설정을 기본값으로 되돌릴까요?") != QMessageBox.Yes:
            return
        for name, v in DEFAULTS.items():
            getattr(self, name).setValue(v, quiet=True)
        for w, i in ((self.tool_type, 0), (self.direction, 0), (self.origin, 0), (self.quality, 1)):
            w.blockSignals(True)
            w.setCurrentIndex(i)
            w.blockSignals(False)
        self._tool_changed()
        if self.cam:
            self.max_depth.setValue(core.auto_depth(self.cam.model), quiet=True)
        self.schedule("path")
        self.status.showMessage("기본값으로 되돌렸습니다.")

    # --- compute (debounced, background thread, stale results dropped)
    def schedule(self, stage):
        if not self.cam:
            return
        if stage == "feed" and self.plan is not None:  # feeds change only the time and the G-code
            self._show_status(self.plan, self.params())
            return
        self.timer.start()

    def _run(self):
        self.gen += 1
        gen, p, cam = self.gen, self.params(), self.cam
        self.status.showMessage("계산 중...")

        def job():
            if gen != self.gen:
                return
            t0 = time.time()
            try:
                res = cam.plan(p)
                res.seconds = time.time() - t0
            except Exception as e:  # noqa: BLE001
                e.tb = traceback.format_exc()
                res = e
            self.bridge.done.emit(gen, res)

        self.pool.submit(job)

    def _on_done(self, gen, res):
        if gen != self.gen:
            return
        if isinstance(res, Exception):
            self.status.showMessage(f"오류: {res}")
            return
        first = self.plan is None
        self.plan = res
        self._redraw(reset=first)
        self._show_status(res, self.params())

    def _show_status(self, plan, p):
        L = plan.lengths()
        if not len(plan.moves) or L[core.CUT] + L[core.PLUNGE] == 0:
            self.status.showMessage("깎을 곳이 없습니다: 엔드밀이 모델의 파인 곳에 들어가지 못합니다. 더 작은 엔드밀을 쓰세요.")
            return
        w, h = plan.xs[-1] - plan.xs[0] + plan.res, plan.ys[-1] - plan.ys[0] + plan.res
        msg = (f"{w:.1f} x {h:.1f} mm, 깊이 {-plan.floor:.2f} mm  |  {plan.levels}단 x {plan.passes}줄  |  "
               f"깎기 {L[core.CUT] / 1000:.2f} m  |  예상 시간 {_fmt_min(plan.minutes(p))}  |  "
               f"덜 깎임 {plan.leftover * 100:.1f}%"
               + (f", 더 깎임 {plan.overcut * 100:.1f}%" if plan.overcut > 0 else "")
               + f"  |  격자 {plan.res:.3f} mm, 계산 {plan.seconds:.1f}초")
        self.status.showMessage(msg)

    # --- drawing
    def _put(self, key, mesh, visible=True, **kw):
        """Add a mesh once, then swap its data in place."""
        if key in self._actors:
            pd, actor = self._actors[key]
            pd.copy_from(mesh)
        else:
            actor = self.plotter.add_mesh(mesh, reset_camera=False, **kw)
            self._actors[key] = (mesh, actor)
        self._actors[key][1].SetVisibility(bool(visible) and mesh.n_points > 0)

    def _surface(self, plan):
        R = plan.result
        st = max(1, int(np.ceil(np.sqrt(R.size / MAX_VIEW_PTS))))
        R, xs, ys = R[::st, ::st], plan.xs[::st], plan.ys[::st]
        marks = self.show_left.isChecked()
        left = plan.leftover_mask[::st, ::st] if marks else np.zeros(R.shape, bool)
        over = plan.overcut_mask[::st, ::st] if marks else np.zeros(R.shape, bool)
        # a one-pixel skirt down to the model's bottom makes the stock look like a block
        bottom = min(-self.cam.model.height, plan.floor - 0.5)
        Z = np.pad(R, 1, constant_values=bottom)
        xp = np.r_[xs[0], xs, xs[-1]]
        yp = np.r_[ys[0], ys, ys[-1]]
        X, Y = np.meshgrid(xp, yp)
        t = np.clip(Z / min(plan.floor, -1e-6), 0, 1)[..., None]
        rgb = STOCK_TOP * (1 - t) + STOCK_DEEP * t
        rgb[Z <= bottom + 1e-9] = STOCK_SIDE
        rgb[1:-1, 1:-1][left] = LEFT_COL
        rgb[1:-1, 1:-1][over] = OVER_COL
        grid = pv.StructuredGrid()
        grid.points = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        grid.dimensions = (len(xp), len(yp), 1)
        grid.point_data["rgb"] = rgb.reshape(-1, 3).astype(np.uint8)
        return grid

    def _path_lines(self, plan, cut):
        m = plan.moves
        if len(m) < 2:
            return pv.PolyData()
        idx = np.arange(1, len(m))
        sel = idx[(m[1:, 0] == core.CUT) == cut]
        if not len(sel):
            return pv.PolyData()
        lines = np.column_stack([np.full(len(sel), 2), sel - 1, sel]).ravel()
        return pv.PolyData(m[:, 1:4].copy(), lines=lines)

    def _model_mesh(self, plan):
        mdl = self.cam.model
        pts = mdl.tris.reshape(-1, 3) - np.array([plan.origin[0], plan.origin[1], mdl.top])
        n = len(mdl.tris)
        faces = np.column_stack([np.full(n, 3), np.arange(3 * n).reshape(-1, 3)]).ravel()
        return pv.PolyData(pts, faces)

    def _redraw(self, reset=False):
        plan = self.plan
        if plan is None:
            return
        self._put("stock", self._surface(plan), scalars="rgb", rgb=True, smooth_shading=False,
                  ambient=0.25, diffuse=0.8, specular=0.1)
        show_path = self.show_path.isChecked()
        self._put("cut", self._path_lines(plan, True) if show_path else pv.PolyData(), show_path,
                  color=CUT_COL, line_width=1.5, lighting=False)
        self._put("move", self._path_lines(plan, False) if show_path else pv.PolyData(), show_path,
                  color=MOVE_COL, line_width=1, lighting=False, opacity=0.3)
        if self.show_model.isChecked() or "model" in self._actors:
            key = (id(self.cam), plan.origin)
            if getattr(self, "_model_key", None) != key:
                self._model_key = key
                self._put("model", self._model_mesh(plan), self.show_model.isChecked(),
                          color=MODEL_COL, opacity=0.35)
            self._actors["model"][1].SetVisibility(self.show_model.isChecked())
        lo = np.array([plan.xs[0], plan.ys[0], min(-self.cam.model.height, plan.floor - 0.5)])
        hi = np.array([plan.xs[-1], plan.ys[-1], 0.0])
        self.gizmo.fit(lo, hi)
        if reset:
            self.plotter.view_isometric()
            self.plotter.reset_camera()
        self.plotter.render()

    # --- file
    def ask_open(self):
        p, _ = QFileDialog.getOpenFileName(self, "STL 열기", "", "STL (*.stl)")
        if p:
            self.open_stl(p)

    def open_stl(self, p):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            model = core.Model.load(p)
            depth = core.auto_depth(model)
        except Exception as e:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "STL 열기", f"열 수 없습니다:\n{e}")
            return
        QApplication.restoreOverrideCursor()
        self.path, self.cam, self.plan = p, core.Cam(model), None
        self.max_depth.setValue(round(depth, 2), quiet=True)
        if self.hint is not None:
            self.plotter.remove_actor(self.hint)
            self.hint = None
        self.setWindowTitle(f"stl2nc - {os.path.basename(p)}")
        sx, sy, sz = model.size
        self.status.showMessage(f"{os.path.basename(p)}: {sx:.1f} x {sy:.1f} x {sz:.1f} mm, "
                                f"삼각형 {len(model.tris):,}. 계산 중...")
        self.timer.start(0)

    def save_nc(self):
        if not self.plan:
            QMessageBox.information(self, "NC 저장", "먼저 STL 을 여세요.")
            return
        if self.timer.isActive() or self.plan.params.path_key != self.params().path_key:
            QMessageBox.information(self, "NC 저장", "계산이 끝난 뒤 다시 눌러 주세요.")
            return
        L = self.plan.lengths()
        if L[core.CUT] + L[core.PLUNGE] == 0:
            QMessageBox.information(self, "NC 저장", "깎을 곳이 없습니다. 더 작은 엔드밀을 쓰세요.")
            return
        base = os.path.splitext(self.path)[0] + ".nc"
        path, _ = QFileDialog.getSaveFileName(self, "NC 저장", base, "G-code (*.nc *.gcode *.tap)")
        if not path:
            return
        n = core.save_nc(path, self.plan, self.params())
        self.status.showMessage(f"저장: {path}  |  {n:,}줄  |  예상 시간 {_fmt_min(self.plan.minutes(self.params()))}")

    def reset_view(self):
        if self.plan:
            self.plotter.view_isometric()
            self.plotter.reset_camera()
            self.plotter.render()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        urls = e.mimeData().urls()
        if urls:
            self.open_stl(urls[0].toLocalFile())

    def closeEvent(self, e):
        self.plotter.close()
        self.pool.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(e)


def main():
    app = QApplication(sys.argv)
    w = Main(sys.argv[1] if len(sys.argv) > 1 else None)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
