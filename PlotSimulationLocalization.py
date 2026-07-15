import numpy as np
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch, Polygon, Ellipse, Arc
from matplotlib.widgets import Button
from matplotlib.patches import FancyArrowPatch
from matplotlib.colors import to_rgba
from matplotlib.transforms import Affine2D

from SimulationEnums import *
import RobotSimulationKalman

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import os
import shutil
from PIL import Image


class PlotSim:
    """
    Key idea:
      - For a bidirectional pair (a<->b) we compute a stable perpendicular based on the unordered
        pair (min(a,b)->max(a,b)). That defines a consistent "side" in screen coordinates.
      - Both directions are drawn on two parallel lanes along that same perpendicular:
           a->b uses +lane, b->a uses -lane
        plus an additional shared side-bias. This removes the endpoint crossing without changing
        the overall look.
      - Msg Max / Msg All now works robustly for object arrays / nested delay containers.
    """

    def __init__(self):
        # ================================
        # State variables
        # ================================
        self.is_running = False
        self.show_line = False
        self.zoom = False
        self.show_predictions = False
        self.finished_sim = False
        self.button_clicked = False
        self.one_step = False
        self.prev_one_step = False
        self.communication = False
        self.curr_time = 0

        self. comms_dict = {
        "channel_type": "BEC",
        "number_of_hops": 1,
        "load_protocol_sim": True,  # whether to run the AC-RLNC protocol simulation or load from file
        "filename": "PlotSimRun"
        }
        # ================================
        # Run simulation
        # ================================
        self.robot_simulation = RobotSimulationKalman.Simulation(
            seed=13,
            delay_type=Delay.SRARQ,
            no_erasures_communication=False,
            communication_error_base=0.3,
            dt=0.1,
            delay_window=10,
            delayed_kalman=True,
            num_robots=5,
            time_steps=300,
            comms_dict=self.comms_dict
        )

        # ================================
        # Tunables / view controls
        # ================================
        self.pred_max_points = 120
        self.figsize_system = (8.0, 8.0)
        self.figsize_zoom = (6.0, 6.0)

        self.edge_mode = "all"           # all / max (per sender)
        self.outgoing_focus_robot = None # None / 0..n-1 (sender)
        self.msg_mode = "max"            # max / all (per sender->receiver)

        self.communication_lines = []
        self.subplot_communication_lines = []
        self.tot_time_steps = int(self.robot_simulation.time_steps) - 1

        # ================================
        # GUI basic layout
        # ================================
        self.deltaX = 0.12
        self.deltaY = 0.50
        self.subplot_x_start = 0.32
        self.subplot_y_start = 0.55
        self.subaxes_lim = 5

        # ================================
        # Main figure
        # ================================
        self.fig_free_space = plt.figure(figsize=(17, 7), facecolor="white")
        self.main_cmap = plt.cm.tab10
        self.axes_color = "white"
        self.text_color = "0.15"

        # ================================
        # Visual scale
        # ================================
        self.robot_draw_scale = 2.7
        self.robot_draw_length = float(self.robot_simulation.robot_length) * self.robot_draw_scale
        self.robot_draw_width = float(self.robot_simulation.robot_width) * self.robot_draw_scale
        self.robot_draw_wheel_radius = float(self.robot_simulation.wheel_radius) * self.robot_draw_scale

        self.robot_diag = float(np.hypot(self.robot_draw_length, self.robot_draw_width))
        self.view_pad_default = self.robot_diag

        # Network geometry tuning
        self.edge_sep = 0.22 * max(self.robot_draw_length, self.robot_draw_width)
        self.edge_margin = 0.72 * max(self.robot_draw_length, self.robot_draw_width)

        # Bidirectional separation controls
        self.bidir_lane = 1.35
        self.bidir_side_bias = 1.35
        self.bidir_rad = 0.22
        self.min_bidir_rad = 0.10

        # Multi-message separation within same sender->receiver
        self.msg_lane = 0.55
        self.msg_rad_lane = 0.02

        # ================================
        # MAIN AXES
        # ================================
        self.main_ax_free_space = self.fig_free_space.add_axes(
            [0.01, 0.05, 0.30, 0.90], facecolor=self.axes_color
        )
        self.main_ax_free_space.set_aspect("equal", adjustable="box")

        lim = float(self.robot_simulation.space_limit)
        pad = self.view_pad_default
        self.main_ax_free_space.set_xlim(-lim - pad, lim + pad)
        self.main_ax_free_space.set_ylim(-lim - pad, lim + pad)

        self.main_ax_free_space.set_xticks([])
        self.main_ax_free_space.set_yticks([])
        for s in self.main_ax_free_space.spines.values():
            s.set_visible(False)
        self.main_ax_free_space.set_title(
            f"Time Step: 0 out of {self.tot_time_steps}", color=self.text_color
        )

        # ================================
        # SUBPLOTS FOR ROBOTS
        # ================================
        self.axes_robot = []
        for i in range(int(self.robot_simulation.num_robots)):
            ax = self.fig_free_space.add_axes([
                self.subplot_x_start + ((i % 5) * self.deltaX),
                self.subplot_y_start - self.deltaY * (i >= 5),
                0.10,
                0.40
            ], facecolor=self.axes_color)

            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(-lim - pad, lim + pad)
            ax.set_ylim(-lim - pad, lim + pad)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)

            ax.set_title(f"Robot {i + 1}", color=self.text_color)
            self.axes_robot.append(ax)

        # Expand buttons per robot
        self.buttons = []
        for i in range(int(self.robot_simulation.num_robots)):
            button_ax = self.fig_free_space.add_axes([
                self.subplot_x_start + ((i % 5) * self.deltaX),
                self.subplot_y_start - self.deltaY * (i >= 5) - 0.05,
                0.10,
                0.04
            ])
            button = Button(button_ax, 'Expand')
            button.on_clicked(self.create_expand_function(i))
            self.buttons.append(button)

        # ================================
        # Car drawings
        # ================================
        self.car_transforms = []
        for i in range(int(self.robot_simulation.num_robots)):
            _, tr = self._make_car_artists(self.main_ax_free_space, self.main_cmap(i))
            self.car_transforms.append(tr)

        # ================================
        # Trajectories
        # ================================
        self.robot_plots = [
            self.main_ax_free_space.plot(
                [], [], linewidth=3.4, color=self.main_cmap(i), solid_capstyle='round', zorder=1
            )[0]
            for i in range(int(self.robot_simulation.num_robots))
        ]

        self.robot_subplots = [
            self.axes_robot[i].plot(
                [], [], linewidth=4.0, color=self.main_cmap(i), solid_capstyle='round', zorder=1
            )[0]
            for i in range(int(self.robot_simulation.num_robots))
        ]

        # Prediction: solid thin black line + X markers
        self.pred_line = [
            self.axes_robot[i].plot([], [], '-', linewidth=1.2, color='k', alpha=0.25, zorder=0)[0]
            for i in range(int(self.robot_simulation.num_robots))
        ]
        self.pred_x = [
            self.axes_robot[i].plot(
                [], [], linestyle='None', marker='x', color='k',
                markersize=5.2, markeredgewidth=1.4, alpha=0.90, zorder=0
            )[0]
            for i in range(int(self.robot_simulation.num_robots))
        ]

        # Buttons
        self.build_buttons()

        plt.show(block=False)
        self.update_plot_aux()

    # ------------------------------------------------------------
    # BUTTON PANEL BUILDER (single column)
    # ------------------------------------------------------------
    def build_buttons(self):
        items = [
            ("Start", self.start),
            ("Stop", self.stop),
            ("Main Line", self.toggle_line),
            ("Zoom In", self.zoom_subplots),
            ("Show Pred", self.show_pred),
            ("Next", self.time_step),
            ("Prev", self.prev_time_step),
            ("Network", self.show_communication),

            ("Max Out", self.toggle_edge_mode),
            ("Focus Out", self.cycle_out_focus),

            ("Msg Max", self.toggle_msg_mode),

            ("Save Zoom", lambda e: self.save_robot_zoom(e, robot_id=0)),
            ("Save All", self.save_full_system),
            ("Save Sys GIF",lambda e: self.save_system_overview_gif(filename="cooperative_system_overview.gif", fps=15)),
            ("Save Est GIF",lambda e: self.save_robot_estimation_zoom_gif(robot_id=0, filename="robot1_estimation_zoom.gif", fps=15, zoom_radius=12.0)),
        ]

        n = len(items)
        top = 0.95
        bottom = 0.05
        available = top - bottom
        gap = 0.010

        h = (available - gap * (n - 1)) / n
        h = max(h, 0.030)
        w = 0.075
        x = 0.91
        y = top - h

        fontsize = 10 if h >= 0.045 else 9

        self._btn_handles = {}
        for label, cb in items:
            ax = plt.axes([x, y, w, h])
            b = Button(ax, label)
            b.on_clicked(cb)
            try:
                b.label.set_fontsize(fontsize)
            except Exception:
                pass
            self._btn_handles[label] = b
            y -= (h + gap)

        self.b_start = self._btn_handles["Start"]
        self.b_stop = self._btn_handles["Stop"]
        self.b_toggle_line = self._btn_handles["Main Line"]
        self.b_zoom = self._btn_handles["Zoom In"]
        self.b_show_pred = self._btn_handles["Show Pred"]
        self.b_next = self._btn_handles["Next"]
        self.b_prev = self._btn_handles["Prev"]
        self.b_network = self._btn_handles["Network"]
        self.b_edge_mode = self._btn_handles["Max Out"]
        self.b_focus_out = self._btn_handles["Focus Out"]
        self.b_msg_mode = self._btn_handles["Msg Max"]

    # ------------------------------------------------------------
    # MAIN CONTROLS
    # ------------------------------------------------------------
    def start(self, event):
        self.is_running = True
        if self.b_start.label._text == "Restart":
            self.finished_sim = True
        self.b_start.label.set_text("Continue")

    def stop(self, event):
        self.is_running = False

    def toggle_line(self, event):
        self.show_line = not self.show_line
        self.button_clicked = True

    def zoom_subplots(self, event):
        self.zoom = not self.zoom
        self.b_zoom.label.set_text("Zoom Out" if self.zoom else "Zoom In")
        self.button_clicked = True

    def show_pred(self, event):
        self.show_predictions = not self.show_predictions
        self.b_show_pred.label.set_text("Hide Pred" if self.show_predictions else "Show Pred")
        self.button_clicked = True

    def time_step(self, event):
        if not self.is_running:
            self.one_step = True

    def prev_time_step(self, event):
        if not self.is_running:
            self.prev_one_step = True

    def show_communication(self, event):
        self.communication = not self.communication
        self.button_clicked = True

    def toggle_edge_mode(self, event):
        self.edge_mode = "max" if self.edge_mode == "all" else "all"
        self._btn_handles["Max Out"].label.set_text("All Out" if self.edge_mode == "max" else "Max Out")
        self.button_clicked = True

    def cycle_out_focus(self, event):
        n = int(self.robot_simulation.num_robots)
        if self.outgoing_focus_robot is None:
            self.outgoing_focus_robot = 0
        else:
            self.outgoing_focus_robot += 1
            if self.outgoing_focus_robot >= n:
                self.outgoing_focus_robot = None

        if self.outgoing_focus_robot is None:
            self._btn_handles["Focus Out"].label.set_text("Focus Out")
        else:
            self._btn_handles["Focus Out"].label.set_text(f"Out R{self.outgoing_focus_robot + 1}")
        self.button_clicked = True

    def toggle_msg_mode(self, event):
        self.msg_mode = "all" if self.msg_mode == "max" else "max"
        self._btn_handles["Msg Max"].label.set_text("Msg All" if self.msg_mode == "all" else "Msg Max")
        self.button_clicked = True

    # ------------------------------------------------------------
    # HELPERS
    # ------------------------------------------------------------
    @staticmethod
    def _decimate_xy(xs, ys, max_points):
        xs = np.asarray(xs, dtype=float).reshape(-1)
        ys = np.asarray(ys, dtype=float).reshape(-1)
        if xs.size <= max_points:
            return xs, ys
        step = max(1, int(np.ceil(xs.size / max_points)))
        return xs[::step], ys[::step]

    @staticmethod
    def _fit_square_bounds(x0, x1, y0, y1, pad=0.0):
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        w = (x1 - x0)
        h = (y1 - y0)
        half = 0.5 * max(w, h) + pad
        if half < 1e-6:
            half = 1.0
        return (cx - half, cx + half, cy - half, cy + half)

    @staticmethod
    def _blend_with_white(rgb, amount):
        amount = float(np.clip(amount, 0.0, 1.0))
        r, g, b = rgb
        return (r * (1 - amount) + 1.0 * amount,
                g * (1 - amount) + 1.0 * amount,
                b * (1 - amount) + 1.0 * amount)

    @staticmethod
    def _flatten_to_ints(obj):
        out = []

        def rec(x):
            if x is None:
                return
            if isinstance(x, (list, tuple, set)):
                for y in x:
                    rec(y)
                return
            if isinstance(x, np.ndarray):
                if x.shape == ():  # ndarray scalar (often dtype=object)
                    rec(x.item())
                else:
                    for y in x.ravel():
                        rec(y)
                return
            try:
                out.append(int(x))
            except Exception:
                pass

        rec(obj)
        return out

    def _get_delays(self, receiver_i, sender_j, t):
        d = self.robot_simulation.single_msg_communication_delay[receiver_i, sender_j, t]
        return self._flatten_to_ints(d)

    def _pair_side_sign(self, a, b):
        u, v = (a, b) if a < b else (b, a)
        return 1.0 if ((u * 17 + v * 31) % 2 == 0) else -1.0

    def _pair_perp(self, positions_xy, a, b):
        u, v = (a, b) if a < b else (b, a)
        p = positions_xy[v] - positions_xy[u]
        n = float(np.linalg.norm(p))
        if n < 1e-9:
            return np.array([0.0, 1.0])
        p = p / n
        return np.array([-p[1], p[0]])

    # ------------------------------------------------------------
    # EXPAND
    # ------------------------------------------------------------
    def create_expand_function(self, i):
        def expand(event):
            t = int(self.curr_time)

            fig, ax = plt.subplots(figsize=self.figsize_zoom, facecolor=self.axes_color)
            ax.set_facecolor(self.axes_color)
            ax.set_aspect("equal", adjustable="box")
            ax.set_axis_off()
            fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

            xs_true = self.robot_simulation.positions[i, 0, :t + 1]
            ys_true = self.robot_simulation.positions[i, 1, :t + 1]
            ax.plot(xs_true, ys_true, linewidth=4.0, color=self.main_cmap(i), solid_capstyle='round')

            xs_all = np.asarray(xs_true, float)
            ys_all = np.asarray(ys_true, float)

            if self.show_predictions:
                xs = self.robot_simulation.positions_estimation[i, 0, :t + 1, t]
                ys = self.robot_simulation.positions_estimation[i, 1, :t + 1, t]
                ax.plot(xs, ys, '-', linewidth=1.2, color='k', alpha=0.25)
                xs_d, ys_d = self._decimate_xy(xs, ys, self.pred_max_points)
                ax.plot(xs_d, ys_d, linestyle='None', marker='x', color='k',
                        markersize=5.2, markeredgewidth=1.4, alpha=0.90)
                xs_all = np.concatenate([xs_all, np.asarray(xs, float).reshape(-1)])
                ys_all = np.concatenate([ys_all, np.asarray(ys, float).reshape(-1)])

            x = float(self.robot_simulation.positions[i, 0, t])
            y = float(self.robot_simulation.positions[i, 1, t])
            theta = float(self.robot_simulation.orientations[i, t])
            self._draw_car(ax, x, y, theta, self.main_cmap(i))

            margin = 1.0 * max(self.robot_draw_length, self.robot_draw_width)
            x0, x1 = float(xs_all.min()), float(xs_all.max())
            y0, y1 = float(ys_all.min()), float(ys_all.max())
            x0, x1, y0, y1 = self._fit_square_bounds(x0, x1, y0, y1, pad=margin)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)

            plt.show()

        return expand

    # ------------------------------------------------------------
    # UPDATE LOOP
    # ------------------------------------------------------------
    def update_plot_aux(self):
        while True:
            self.update_plot()
            self.finished_sim = False

    def update_plot(self):
        curr_time = 0
        while curr_time <= int(self.robot_simulation.t) - 1:

            if self.finished_sim:
                return

            if curr_time == int(self.robot_simulation.t) - 1:
                self.b_start.label.set_text("Restart")
                self.is_running = False
                plt.pause(0.01)

            self.curr_time = int(curr_time)
            self.main_ax_free_space.set_title(
                f"Time Step: {curr_time} out of {self.tot_time_steps}", color=self.text_color
            )

            while (not self.is_running and curr_time > 0 and
                   not self.button_clicked and not self.one_step and not self.prev_one_step):
                plt.pause(0.005)

            if not self.is_running and (self.button_clicked or curr_time == 0) and \
                    not self.one_step and not self.prev_one_step:
                self.button_clicked = False
            else:
                if self.one_step:
                    self.one_step = False
                if self.prev_one_step:
                    self.prev_one_step = False
                    curr_time = max(curr_time - 1, 0)
                else:
                    curr_time = min(curr_time + 1, self.tot_time_steps)

            for i in range(int(self.robot_simulation.num_robots)):
                if self.show_line:
                    self.robot_plots[i].set_data(
                        self.robot_simulation.positions[i, 0, 0:curr_time + 1],
                        self.robot_simulation.positions[i, 1, 0:curr_time + 1]
                    )
                else:
                    self.robot_plots[i].set_data([], [])

                self.robot_subplots[i].set_data(
                    self.robot_simulation.positions[i, 0, 0:curr_time + 1],
                    self.robot_simulation.positions[i, 1, 0:curr_time + 1]
                )

                if self.zoom:
                    self.axes_robot[i].set_xlim(
                        self.robot_simulation.positions[i, 0, curr_time] - self.subaxes_lim,
                        self.robot_simulation.positions[i, 0, curr_time] + self.subaxes_lim
                    )
                    self.axes_robot[i].set_ylim(
                        self.robot_simulation.positions[i, 1, curr_time] - self.subaxes_lim,
                        self.robot_simulation.positions[i, 1, curr_time] + self.subaxes_lim
                    )
                else:
                    lim = float(self.robot_simulation.space_limit)
                    pad = self.view_pad_default
                    self.axes_robot[i].set_xlim(-lim - pad, lim + pad)
                    self.axes_robot[i].set_ylim(-lim - pad, lim + pad)

                if self.show_predictions:
                    xs = self.robot_simulation.positions_estimation[i, 0, :curr_time + 1, curr_time]
                    ys = self.robot_simulation.positions_estimation[i, 1, :curr_time + 1, curr_time]
                    self.pred_line[i].set_data(xs, ys)
                    xs_d, ys_d = self._decimate_xy(xs, ys, self.pred_max_points)
                    self.pred_x[i].set_data(xs_d, ys_d)
                else:
                    self.pred_line[i].set_data([], [])
                    self.pred_x[i].set_data([], [])

                x = float(self.robot_simulation.positions[i, 0, curr_time])
                y = float(self.robot_simulation.positions[i, 1, curr_time])
                theta = float(self.robot_simulation.orientations[i, curr_time])

                tr = self.car_transforms[i]
                tr.clear()
                tr.rotate(theta)
                tr.translate(x, y)

            if self.communication:
                self.plot_communication_lines(curr_time)
            else:
                self.clear_communication_lines()

            plt.draw()
            plt.pause(0.005)

    # ------------------------------------------------------------
    # CAR DRAWING
    # ------------------------------------------------------------
    @staticmethod
    def _tint(rgba, factor):
        r, g, b, a = rgba
        r = min(max(r * factor, 0.0), 1.0)
        g = min(max(g * factor, 0.0), 1.0)
        b = min(max(b * factor, 0.0), 1.0)
        return (r, g, b, a)

    def _make_car_artists(self, ax, base_color):
        L = float(self.robot_draw_length)
        W = float(self.robot_draw_width)
        R = float(self.robot_draw_wheel_radius)

        base_rgba = to_rgba(base_color)
        edge_rgba = self._tint(base_rgba, 0.55)
        roof_rgba = self._tint(base_rgba, 1.18)
        shade_rgba = self._tint(base_rgba, 0.75)

        tr = Affine2D()
        artists = []

        artists.append(Ellipse((0.55 * L, 0.0), width=1.05 * L, height=0.55 * W,
                               facecolor='0.0', edgecolor='none', alpha=0.10, zorder=2))

        wheel_w = 2.6 * R
        wheel_h = 1.45 * R
        wheel_x = (0.18 * L, 0.82 * L)
        wheel_y = (0.46 * W, -0.46 * W)

        for xw in wheel_x:
            for yw in wheel_y:
                tire = FancyBboxPatch(
                    (xw - 0.5 * wheel_w, yw - 0.5 * wheel_h),
                    wheel_w, wheel_h,
                    boxstyle=f"round,pad=0.0,rounding_size={0.42 * R}",
                    facecolor='0.08',
                    edgecolor='0.0',
                    linewidth=0.8,
                    zorder=4
                )
                hub = Circle((xw, yw), 0.38 * R, facecolor='0.80', edgecolor='0.25', linewidth=0.5, zorder=4.5)
                artists.extend([tire, hub])

        body = FancyBboxPatch(
            (0.0, -0.5 * W),
            L, W,
            boxstyle=f"round,pad=0.02,rounding_size={0.30 * W}",
            linewidth=1.3,
            edgecolor=edge_rgba,
            facecolor=base_rgba,
            zorder=6
        )
        artists.append(body)

        artists.append(Rectangle((0.02 * L, -0.5 * W), 0.96 * L, 0.42 * W,
                                 facecolor=shade_rgba, edgecolor='none', alpha=0.22, zorder=7))

        roof = FancyBboxPatch(
            (0.27 * L, -0.30 * W),
            0.46 * L, 0.60 * W,
            boxstyle=f"round,pad=0.02,rounding_size={0.22 * W}",
            linewidth=0.8,
            edgecolor=edge_rgba,
            facecolor=roof_rgba,
            alpha=0.95,
            zorder=8
        )
        artists.append(roof)

        ws = Polygon(
            [(0.68 * L,  0.25 * W),
             (0.93 * L,  0.17 * W),
             (0.93 * L, -0.17 * W),
             (0.68 * L, -0.25 * W)],
            closed=True, facecolor='0.02', edgecolor='none', alpha=0.85, zorder=9
        )
        artists.append(ws)

        hl1 = Circle((0.98 * L, 0.22 * W), 0.12 * R, facecolor='1.0', edgecolor='0.7', linewidth=0.3, zorder=9.1)
        hl2 = Circle((0.98 * L, -0.22 * W), 0.12 * R, facecolor='1.0', edgecolor='0.7', linewidth=0.3, zorder=9.1)
        artists.extend([hl1, hl2])

        for xw in wheel_x:
            for yw in wheel_y:
                artists.append(Arc((xw, yw), width=2.9 * R, height=2.9 * R,
                                   theta1=210, theta2=330, edgecolor=edge_rgba, linewidth=0.95, zorder=9.2))

        artists.append(Polygon([(L, 0.0), (0.94 * L, 0.13 * W), (0.94 * L, -0.13 * W)],
                               closed=True, facecolor=edge_rgba, edgecolor='none', alpha=0.32, zorder=9.3))

        for a in artists:
            a.set_transform(tr + ax.transData)
            ax.add_patch(a)

        return artists, tr

    def _draw_car(self, ax, x, y, theta, color):
        _, tr = self._make_car_artists(ax, color)
        tr.rotate(theta)
        tr.translate(x, y)
        return tr

    # ------------------------------------------------------------
    # COMMUNICATION
    # ------------------------------------------------------------
    def delay_to_style(self, delay):
        dw = max(int(self.robot_simulation.delay_window), 1)
        d = max(min(int(delay), dw), 0)
        x = d / dw
        norm = x ** 2.6

        light = (1.0, 0.70, 0.70)
        dark = (0.16, 0.00, 0.00)
        color = (
            light[0] * (1 - norm) + dark[0] * norm,
            light[1] * (1 - norm) + dark[1] * norm,
            light[2] * (1 - norm) + dark[2] * norm,
        )

        linewidth = 1.4 + 10.6 * norm
        mutation_scale = 14 + 34 * norm
        return color, linewidth, mutation_scale, norm

    def _arrow_effects(self, lw):
        return [pe.Stroke(linewidth=float(lw) + 2.4, foreground='white'), pe.Normal()]

    def _collect_edges(self, t):
        n = int(self.robot_simulation.num_robots)
        pos = self.robot_simulation.positions[:, :, t].astype(float)

        per_sender = {sender: {} for sender in range(n)}
        for recv in range(n):
            for sender in range(n):
                if recv == sender:
                    continue
                if not self.robot_simulation.communication_per_time_slot[recv, sender, t]:
                    continue
                if self.outgoing_focus_robot is not None and sender != self.outgoing_focus_robot:
                    continue

                delays = self._get_delays(recv, sender, t)
                if not delays:
                    continue
                delays = sorted(delays)
                if self.msg_mode == "max":
                    delays = [max(delays)]

                per_sender[sender][recv] = {
                    "sender": sender,
                    "recv": recv,
                    "start": pos[sender].copy(),
                    "end": pos[recv].copy(),
                    "delays": delays
                }

        if self.edge_mode == "max":
            for sender in range(n):
                if not per_sender[sender]:
                    continue
                best_recv = None
                best_d = -1
                for recv, e in per_sender[sender].items():
                    dmax = max(e["delays"])
                    if dmax > best_d:
                        best_d = dmax
                        best_recv = recv
                keep = per_sender[sender][best_recv]
                per_sender[sender] = {best_recv: keep}

        edges = []
        for sender in range(n):
            edges.extend(list(per_sender[sender].values()))
        return edges

    def _offset_edge_points(self, start_pos, end_pos, shift_units, perp_override=None):
        v = end_pos - start_pos
        nv = float(np.linalg.norm(v))
        if nv < 1e-9:
            return start_pos, end_pos, 1.0

        u = v / nv
        if perp_override is None:
            perp = np.array([-u[1], u[0]])
        else:
            perp = np.asarray(perp_override, dtype=float)

        start_pos = start_pos + u * self.edge_margin
        end_pos = end_pos - u * self.edge_margin

        shift = shift_units * self.edge_sep
        start_pos = start_pos + perp * shift
        end_pos = end_pos + perp * shift

        return start_pos, end_pos, nv

    def _layout_and_expand_messages(self, edges, positions_xy):
        exists_dir = {(e["sender"], e["recv"]) for e in edges}

        by_sender = {}
        for e in edges:
            by_sender.setdefault(e["sender"], []).append(e)

        render = []
        for sender, lst in by_sender.items():
            def ang(e):
                v = e["end"] - e["start"]
                return float(np.arctan2(v[1], v[0]))

            lst_sorted = sorted(lst, key=ang)
            m = len(lst_sorted)
            fan = [(k - (m - 1) / 2.0) for k in range(m)]

            for fan_idx, e in zip(fan, lst_sorted):
                recv = e["recv"]
                bidir = ((recv, sender) in exists_dir)

                side = self._pair_side_sign(sender, recv)
                pair_perp = self._pair_perp(positions_xy, sender, recv) if bidir else None

                # Keep old "nice" look:
                shift_base = 0.22 * float(fan_idx)

                if bidir:
                    # same side bias for both directions
                    shift_base += side * self.bidir_side_bias
                    # lane separation between directions (stable in screen coords!)
                    dir_lane = 1.0 if sender < recv else -1.0
                    shift_base += dir_lane * self.bidir_lane
                else:
                    shift_base += (0.18 if (sender + recv) % 2 == 0 else -0.18)

                # curvature
                if bidir:
                    rad = side * self.bidir_rad
                else:
                    rad = 0.10 * float(fan_idx)

                delays = e["delays"]
                dmax = max(delays)
                k = len(delays)
                msg_centers = [(ii - (k - 1) / 2.0) for ii in range(k)]

                for msg_rank, delay in enumerate(delays):
                    msg_off = msg_centers[msg_rank] * self.msg_lane
                    shift_units = shift_base + msg_off

                    start, end, dist = self._offset_edge_points(
                        e["start"], e["end"], shift_units, perp_override=pair_perp
                    )

                    rad_eff = rad + (self.msg_rad_lane * msg_off)
                    rad_eff = rad_eff / (1.0 + dist / 380.0)
                    if bidir and abs(rad_eff) < self.min_bidir_rad:
                        rad_eff = self.min_bidir_rad * (1.0 if rad_eff >= 0 else -1.0)

                    color, lw, ms, norm = self.delay_to_style(delay)

                    if self.msg_mode == "all" and delay != dmax:
                        rel = delay / max(dmax, 1)
                        whiten = 0.55 + 0.35 * (1.0 - min(rel, 1.0))
                        color = self._blend_with_white(color, whiten)
                        lw = max(1.0, lw * 0.55)
                        ms = max(10.0, ms * 0.70)

                    render.append((delay, recv, start, end, rad_eff, lw, ms, color, norm))

        render.sort(key=lambda x: x[0])
        return render

    def plot_communication_lines(self, t):
        self.clear_communication_lines()

        edges = self._collect_edges(t)
        positions_xy = self.robot_simulation.positions[:, :, t].astype(float)
        render_edges = self._layout_and_expand_messages(edges, positions_xy)

        for delay, recv_i, start_pos, end_pos, rad, lw, ms, color, norm in render_edges:
            arrow = FancyArrowPatch(
                start_pos, end_pos,
                color=color,
                linewidth=lw,
                alpha=1.0,
                arrowstyle='-|>',
                mutation_scale=ms,
                connectionstyle=f"arc3,rad={rad}",
                zorder=2 + 0.8 * norm
            )
            arrow.set_path_effects(self._arrow_effects(lw))
            self.main_ax_free_space.add_patch(arrow)
            self.communication_lines.append(arrow)

            subplot_line, = self.axes_robot[recv_i].plot(
                [start_pos[0], end_pos[0]],
                [start_pos[1], end_pos[1]],
                color=color,
                linewidth=max(1.0, lw * 0.75),
                alpha=1.0,
                linestyle='-',
                solid_capstyle='round',
                zorder=2 + 0.8 * norm
            )
            subplot_line.set_path_effects(self._arrow_effects(max(1.0, lw * 0.75)))
            self.subplot_communication_lines.append(subplot_line)

    def clear_communication_lines(self):
        for item in self.communication_lines:
            try:
                item.remove()
            except Exception:
                pass
        for item in self.subplot_communication_lines:
            try:
                item.remove()
            except Exception:
                pass
        self.communication_lines = []
        self.subplot_communication_lines = []

    # ------------------------------------------------------------
    # SAVING
    # ------------------------------------------------------------
    def _compute_bounds_system(self, t):
        pos = self.robot_simulation.positions
        if self.show_line:
            xs = pos[:, 0, :t + 1].reshape(-1)
            ys = pos[:, 1, :t + 1].reshape(-1)
        else:
            xs = pos[:, 0, t].reshape(-1)
            ys = pos[:, 1, t].reshape(-1)

        x0, x1 = float(xs.min()), float(xs.max())
        y0, y1 = float(ys.min()), float(ys.max())
        margin = 1.0 * max(self.robot_draw_length, self.robot_draw_width)
        return self._fit_square_bounds(x0, x1, y0, y1, pad=margin)

    def save_full_system(self, event=None):
        t = int(self.curr_time)
        filename = f"system_only_t{t}.pdf"

        fig, ax = plt.subplots(figsize=self.figsize_system, facecolor=self.axes_color)
        ax.set_facecolor(self.axes_color)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

        x0, x1, y0, y1 = self._compute_bounds_system(t)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)

        if self.show_line:
            for i in range(int(self.robot_simulation.num_robots)):
                ax.plot(
                    self.robot_simulation.positions[i, 0, 0:t + 1],
                    self.robot_simulation.positions[i, 1, 0:t + 1],
                    linewidth=3.1,
                    color=self.main_cmap(i),
                    solid_capstyle='round',
                    zorder=1
                )

        if self.communication:
            edges = self._collect_edges(t)
            positions_xy = self.robot_simulation.positions[:, :, t].astype(float)
            render_edges = self._layout_and_expand_messages(edges, positions_xy)
            for delay, recv_i, start_pos, end_pos, rad, lw, ms, color, norm in render_edges:
                arrow = FancyArrowPatch(
                    start_pos, end_pos,
                    color=color,
                    linewidth=lw,
                    alpha=1.0,
                    arrowstyle='-|>',
                    mutation_scale=ms,
                    connectionstyle=f"arc3,rad={rad}",
                    zorder=2 + 0.8 * norm
                )
                arrow.set_path_effects(self._arrow_effects(lw))
                ax.add_patch(arrow)

        for i in range(int(self.robot_simulation.num_robots)):
            x = float(self.robot_simulation.positions[i, 0, t])
            y = float(self.robot_simulation.positions[i, 1, t])
            theta = float(self.robot_simulation.orientations[i, t])
            self._draw_car(ax, x, y, theta, self.main_cmap(i))

        fig.savefig(filename, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"[SAVED] {filename}")

    def save_robot_zoom(self, event=None, robot_id=0):
        r = int(robot_id)
        t = int(self.curr_time)
        filename = f"robot{r + 1}_zoom_t{t}.pdf"

        fig, ax = plt.subplots(figsize=self.figsize_zoom, facecolor=self.axes_color)
        ax.set_facecolor(self.axes_color)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

        xs_true = self.robot_simulation.positions[r, 0, :t + 1]
        ys_true = self.robot_simulation.positions[r, 1, :t + 1]
        ax.plot(xs_true, ys_true, linewidth=4.0, color=self.main_cmap(r), solid_capstyle='round', zorder=1)

        xs_all = np.asarray(xs_true, float)
        ys_all = np.asarray(ys_true, float)

        if self.show_predictions:
            xs_est = self.robot_simulation.positions_estimation[r, 0, :t + 1, t]
            ys_est = self.robot_simulation.positions_estimation[r, 1, :t + 1, t]
            ax.plot(xs_est, ys_est, '-', linewidth=1.2, color='k', alpha=0.25, zorder=0)
            xs_d, ys_d = self._decimate_xy(xs_est, ys_est, self.pred_max_points)
            ax.plot(xs_d, ys_d, linestyle='None', marker='x', color='k',
                    markersize=5.2, markeredgewidth=1.4, alpha=0.90, zorder=0)

            xs_all = np.concatenate([xs_all, np.asarray(xs_est, float).reshape(-1)])
            ys_all = np.concatenate([ys_all, np.asarray(ys_est, float).reshape(-1)])

        x = float(self.robot_simulation.positions[r, 0, t])
        y = float(self.robot_simulation.positions[r, 1, t])
        theta = float(self.robot_simulation.orientations[r, t])
        self._draw_car(ax, x, y, theta, self.main_cmap(r))

        margin = 1.0 * max(self.robot_draw_length, self.robot_draw_width)
        x0, x1 = float(xs_all.min()), float(xs_all.max())
        y0, y1 = float(ys_all.min()), float(ys_all.max())
        x0, x1, y0, y1 = self._fit_square_bounds(x0, x1, y0, y1, pad=margin)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)

        fig.savefig(filename, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"[SAVED] {filename}")
        
    def save_system_overview_gif(
        self,
        filename="cooperative_system_overview.gif",
        fps=15,
        dpi=120
    ):

        temp_dir = "_system_gif_frames"

        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

        os.makedirs(temp_dir)

        total_frames = int(self.robot_simulation.time_steps)

        for t in range(total_frames):

            fig, ax = plt.subplots(
                figsize=self.figsize_system,
                facecolor=self.axes_color
            )

            ax.set_facecolor(self.axes_color)
            ax.set_aspect("equal", adjustable="box")
            ax.set_axis_off()

            fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

            x0, x1, y0, y1 = self._compute_bounds_system(t)

            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)

            # trajectories
            if self.show_line:

                for i in range(int(self.robot_simulation.num_robots)):

                    ax.plot(
                        self.robot_simulation.positions[i, 0, :t + 1],
                        self.robot_simulation.positions[i, 1, :t + 1],
                        linewidth=3.0,
                        color=self.main_cmap(i),
                        solid_capstyle='round',
                        zorder=1
                    )

            # communication
            if self.communication:

                edges = self._collect_edges(t)

                positions_xy = self.robot_simulation.positions[:, :, t].astype(float)

                render_edges = self._layout_and_expand_messages(
                    edges,
                    positions_xy
                )

                for delay, recv_i, start_pos, end_pos, rad, lw, ms, color, norm in render_edges:

                    arrow = FancyArrowPatch(
                        start_pos,
                        end_pos,
                        color=color,
                        linewidth=lw,
                        alpha=1.0,
                        arrowstyle='-|>',
                        mutation_scale=ms,
                        connectionstyle=f"arc3,rad={rad}",
                        zorder=2 + 0.8 * norm
                    )

                    arrow.set_path_effects(self._arrow_effects(lw))

                    ax.add_patch(arrow)

            # cars
            for i in range(int(self.robot_simulation.num_robots)):

                x = float(self.robot_simulation.positions[i, 0, t])
                y = float(self.robot_simulation.positions[i, 1, t])
                theta = float(self.robot_simulation.orientations[i, t])

                self._draw_car(
                    ax,
                    x,
                    y,
                    theta,
                    self.main_cmap(i)
                )

            frame_path = os.path.join(
                temp_dir,
                f"frame_{t:04d}.png"
            )

            fig.savefig(
                frame_path,
                facecolor=fig.get_facecolor(),
                dpi=dpi
            )

            plt.close(fig)

        frames = []

        for t in range(total_frames):

            frame_path = os.path.join(
                temp_dir,
                f"frame_{t:04d}.png"
            )

            frames.append(
                Image.open(frame_path).convert(
                    "P",
                    palette=Image.ADAPTIVE
                )
            )

        frames[0].save(
            filename,
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / fps),
            loop=0,
            optimize=True
        )

        for frame in frames:
            frame.close()

        shutil.rmtree(temp_dir)

        print(f"[SAVED GIF] {filename}")

    def save_robot_estimation_zoom_gif(
        self,
        robot_id=0,
        filename="robot_estimation_zoom.gif",
        fps=15,
        dpi=120,
        zoom_radius=12.0
    ):

        temp_dir = "_robot_estimation_frames"

        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

        os.makedirs(temp_dir)

        r = int(robot_id)

        total_frames = int(self.robot_simulation.time_steps)

        for t in range(total_frames):

            fig, ax = plt.subplots(
                figsize=self.figsize_zoom,
                facecolor=self.axes_color
            )

            ax.set_facecolor(self.axes_color)
            ax.set_aspect("equal", adjustable="box")
            ax.set_axis_off()

            fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

            # TRUE TRAJECTORY
            xs_true = self.robot_simulation.positions[r, 0, :t + 1]
            ys_true = self.robot_simulation.positions[r, 1, :t + 1]

            ax.plot(
                xs_true,
                ys_true,
                linewidth=4.0,
                color=self.main_cmap(r),
                solid_capstyle='round',
                zorder=2
            )

            # ESTIMATION
            xs_est = self.robot_simulation.positions_estimation[
                r, 0, :t + 1, t
            ]

            ys_est = self.robot_simulation.positions_estimation[
                r, 1, :t + 1, t
            ]

            ax.plot(
                xs_est,
                ys_est,
                '-',
                linewidth=1.4,
                color='k',
                alpha=0.25,
                zorder=1
            )

            xs_d, ys_d = self._decimate_xy(
                xs_est,
                ys_est,
                self.pred_max_points
            )

            ax.plot(
                xs_d,
                ys_d,
                linestyle='None',
                marker='x',
                color='k',
                markersize=5.2,
                markeredgewidth=1.4,
                alpha=0.90,
                zorder=3
            )

            # CURRENT ROBOT
            x = float(self.robot_simulation.positions[r, 0, t])
            y = float(self.robot_simulation.positions[r, 1, t])
            theta = float(self.robot_simulation.orientations[r, t])

            self._draw_car(
                ax,
                x,
                y,
                theta,
                self.main_cmap(r)
            )

            # CAMERA FOLLOW
            ax.set_xlim(
                x - zoom_radius,
                x + zoom_radius
            )

            ax.set_ylim(
                y - zoom_radius,
                y + zoom_radius
            )

            frame_path = os.path.join(
                temp_dir,
                f"frame_{t:04d}.png"
            )

            fig.savefig(
                frame_path,
                facecolor=fig.get_facecolor(),
                dpi=dpi
            )

            plt.close(fig)

        frames = []

        for t in range(total_frames):

            frame_path = os.path.join(
                temp_dir,
                f"frame_{t:04d}.png"
            )

            frames.append(
                Image.open(frame_path).convert(
                    "P",
                    palette=Image.ADAPTIVE
                )
            )

        frames[0].save(
            filename,
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / fps),
            loop=0,
            optimize=True
        )

        for frame in frames:
            frame.close()

        shutil.rmtree(temp_dir)

        print(f"[SAVED GIF] {filename}")

if __name__ == "__main__":
    PlotSim()
