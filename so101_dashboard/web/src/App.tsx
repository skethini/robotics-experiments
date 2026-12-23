import { useCallback, useEffect, useRef, useState } from "react";
import {
  CameraFrame,
  DashboardState,
  EMPTY_STATE,
  JOINTS,
  JointName,
  Vec3,
  postCommand,
} from "./api";
import { RobotScene } from "./RobotScene";

const JOINT_LABELS: Record<JointName, string> = {
  shoulder_pan: "shoulder pan",
  shoulder_lift: "shoulder lift",
  elbow_flex: "elbow flex",
  wrist_flex: "wrist flex",
  wrist_roll: "wrist roll",
  gripper: "gripper",
};

function cm(meters: number | null | undefined): string {
  if (meters == null || Number.isNaN(meters)) {
    return "—";
  }
  return `${(meters * 100).toFixed(1)} cm`;
}

function mm(value: Vec3 | null | undefined): string {
  if (value == null) {
    return "—";
  }
  return `${value.x.toFixed(1)}, ${value.y.toFixed(1)}, ${value.z.toFixed(1)} mm`;
}

function numberText(value: number | null | undefined, digits = 1): string {
  if (value == null || Number.isNaN(value)) {
    return "—";
  }
  return value.toFixed(digits);
}

export function App() {
  const [state, setState] = useState<DashboardState>(EMPTY_STATE);
  const [notice, setNotice] = useState<string | null>(null);
  const [camera, setCamera] = useState<CameraFrame>({ connected: false, fps: 0, latency_ms: null });
  const [draftJoints, setDraftJoints] = useState<Partial<Record<JointName, number>>>({});
  const [dragging, setDragging] = useState<JointName | null>(null);
  const imageRef = useRef<HTMLImageElement>(null);
  const stateRef = useRef(state);
  stateRef.current = state;

  const run = useCallback(async (path: string, body?: unknown) => {
    try {
      setNotice(await postCommand(path, body));
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "The request failed.");
    }
  }, []);

  useEffect(() => {
    let socket: WebSocket | null = null;
    let closed = false;
    let retry: number | undefined;

    const connect = () => {
      const protocol = window.location.protocol === "https:" ? "wss" : "ws";
      socket = new WebSocket(`${protocol}://${window.location.host}/ws`);
      socket.onmessage = (event) => {
        const message = JSON.parse(event.data as string) as { type: string } & DashboardState & CameraFrame;
        if (message.type === "state") {
          setState(message);
          return;
        }
        if (message.type === "camera") {
          setCamera(message);
          if (message.jpeg_b64 && imageRef.current) {
            imageRef.current.src = `data:image/jpeg;base64,${message.jpeg_b64}`;
          }
        }
      };
      socket.onclose = () => {
        if (!closed) {
          retry = window.setTimeout(connect, 1500);
        }
      };
    };
    connect();
    return () => {
      closed = true;
      window.clearTimeout(retry);
      socket?.close();
    };
  }, []);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const current = stateRef.current;
      const target = event.target as HTMLElement | null;
      const typing = target && ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName);
      if (typing || event.repeat || !current.connected || current.mode !== "cartesian" || !current.control_enabled) {
        return;
      }
      const step = current.increment_m;
      const moves: Record<string, [number, number, number, string]> = {
        a: [-step, 0, 0, "keep"],
        d: [step, 0, 0, "keep"],
        w: [0, step, 0, "keep"],
        s: [0, -step, 0, "keep"],
        r: [0, 0, step, "keep"],
        f: [0, 0, -step, "keep"],
        o: [0, 0, 0, "open"],
        c: [0, 0, 0, "close"],
      };
      const key = event.key.toLowerCase();
      if (key === " ") {
        event.preventDefault();
        void run("/api/stop");
        return;
      }
      const move = moves[key];
      if (!move) {
        return;
      }
      event.preventDefault();
      void run("/api/cartesian", { dx: move[0], dy: move[1], dz: move[2], gripper: move[3] });
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [run]);

  const measuredReady = JOINTS.some((name) => state.joints[name]?.measured != null);
  const cartesianOn = state.connected && state.mode === "cartesian" && state.control_enabled && !state.estop;
  const jointOn = state.connected && state.mode === "joint" && state.control_enabled && !state.estop;
  const banner = notice || state.message;

  return (
    <div className="app">
      <header>
        <div>
          <p className="eyebrow">SO-101 follower</p>
          <h1>Desktop teleoperation</h1>
        </div>
        <div className="header-status">
          <span className={state.connected ? "pill ok" : "pill"}>{state.connected ? "Connected" : "Disconnected"}</span>
          <span className="pill">{state.mode}</span>
          <span className={state.torque_enabled ? "pill warn" : "pill"}>{state.torque_enabled ? "Torque on" : "Torque off"}</span>
          {state.busy && <span className="pill warn">Moving</span>}
        </div>
        <button className="estop" onClick={() => void run("/api/estop")}>
          Emergency stop
        </button>
      </header>

      <p className={state.estop || notice ? "banner alert" : "banner"}>{banner}</p>

      <main>
        <section className="panel scene-panel">
          <div className="panel-title">
            <h2>Arm</h2>
            <p>Drag to rotate. Scroll to zoom. Green marker is the measured gripper. Orange is the target.</p>
          </div>
          <div className="scene">
            <RobotScene state={state} hasMeasurement={measuredReady} />
            {!measuredReady && <div className="scene-note">The model appears after the first joint reading.</div>}
          </div>
          <dl className="pose">
            <div>
              <dt>Measured</dt>
              <dd>
                {cm(state.actual_ee?.x)} , {cm(state.actual_ee?.y)} ,{" "}
                {cm(state.actual_ee == null ? null : state.actual_ee.z + state.height_offset_m)}
              </dd>
            </div>
            <div>
              <dt>Target</dt>
              <dd>
                {cm(state.target_ee?.x)} , {cm(state.target_ee?.y)} ,{" "}
                {cm(state.target_ee == null ? null : state.target_ee.z + state.height_offset_m)}
              </dd>
            </div>
            <div>
              <dt>Lowest point</dt>
              <dd>{cm(state.lowest_m)}</dd>
            </div>
          </dl>
          <p className="legend">
            Red X, green Y, blue Z in the robot base. +Z is up, +X points out along the arm at the zero pose, and +Y is to the left. Keys use that frame. The camera is display-only and does not steer the arm. The red sheet is the height limit.
          </p>
        </section>

        <section className="panel">
          <div className="panel-title">
            <h2>Camera</h2>
            <p>Main camera, cropped to the ramp and arm.</p>
          </div>
          <div className="camera-frame">
            <img ref={imageRef} alt="Wrist or overhead camera" />
            {!camera.connected && <div className="scene-note">{camera.error || "No camera frame yet."}</div>}
          </div>
          <p className="meta">
            {camera.connected ? "Camera connected" : "Camera disconnected"}
            {" · "}
            {camera.fps ? `${camera.fps.toFixed(1)} fps` : "fps —"}
            {" · "}
            {camera.latency_ms != null ? `${camera.latency_ms.toFixed(0)} ms capture` : "latency —"}
          </p>
        </section>

        <section className="panel">
          <div className="panel-title">
            <h2>Control</h2>
            <p>Monitor is the startup mode. Enabling control holds the current pose, then accepts commands.</p>
          </div>
          <div className="mode-row">
            <button onClick={() => void run("/api/connect")} disabled={state.connected && !state.estop}>
              Connect
            </button>
            <button onClick={() => void run("/api/mode", { mode: "monitor" })} disabled={!state.connected}>
              Monitor
            </button>
            <button onClick={() => void run("/api/mode", { mode: "cartesian" })} disabled={!state.connected || state.estop}>
              Cartesian
            </button>
            <button onClick={() => void run("/api/mode", { mode: "joint" })} disabled={!state.connected || state.estop}>
              Joint
            </button>
            <button onClick={() => void run("/api/reconnect")}>Reconnect</button>
          </div>

          <div className="pad">
            {(
              [
                ["X+", 1, 0, 0],
                ["X−", -1, 0, 0],
                ["Y+", 0, 1, 0],
                ["Y−", 0, -1, 0],
                ["Z+", 0, 0, 1],
                ["Z−", 0, 0, -1],
              ] as const
            ).map(([label, x, y, z]) => (
              <button
                key={label}
                disabled={!cartesianOn || state.busy}
                onClick={() =>
                  void run("/api/cartesian", {
                    dx: x * state.increment_m,
                    dy: y * state.increment_m,
                    dz: z * state.increment_m,
                    gripper: "keep",
                  })
                }
              >
                {label}
              </button>
            ))}
            <button disabled={!cartesianOn || state.busy} onClick={() => void run("/api/cartesian", { gripper: "open" })}>
              Open (O)
            </button>
            <button disabled={!cartesianOn || state.busy} onClick={() => void run("/api/cartesian", { gripper: "close" })}>
              Close (C)
            </button>
            <button disabled={!cartesianOn} onClick={() => void run("/api/stop")}>
              Stop (space)
            </button>
          </div>
          <p className="meta">Keys, while this window is focused and Cartesian control is on: A/D X, W/S Y, R/F Z, O/C gripper, space stops the move.</p>

          <div className="zero-row">
            <button disabled={!state.connected || state.busy || state.estop} onClick={() => void run("/api/zero")}>
              Set joints to zero
            </button>
            <p>Hold the arm in the pose that should be the model zero, then press this. It stores those five joint readings and does not move the motors.</p>
          </div>

          <form
            className="settings"
            onSubmit={(event) => {
              event.preventDefault();
              const form = new FormData(event.currentTarget);
              void run("/api/settings", {
                increment_m: Number(form.get("increment_cm")) / 100,
                speed_deg_s: Number(form.get("speed")),
                min_height_m: Number(form.get("height_cm")) / 100,
                height_offset_m: Number(form.get("offset_cm")) / 100,
              });
            }}
          >
            <label>
              Step (cm)
              <input name="increment_cm" type="number" min="0.1" max="1" step="0.1" defaultValue={state.increment_m * 100} key={`step-${state.increment_m}`} />
            </label>
            <label>
              Speed (deg/s)
              <input name="speed" type="number" min="1" max="15" step="1" defaultValue={state.speed_deg_s} key={`speed-${state.speed_deg_s}`} />
            </label>
            <label>
              Min height (cm)
              <input name="height_cm" type="number" min="-5" max="20" step="0.5" defaultValue={state.min_height_m * 100} key={`height-${state.min_height_m}`} />
            </label>
            <label>
              Desk offset (cm)
              <input name="offset_cm" type="number" min="-10" max="10" step="0.1" defaultValue={state.height_offset_m * 100} key={`offset-${state.height_offset_m}`} />
            </label>
            <button type="submit">Apply</button>
          </form>
          <p className="meta">
            Heights are above the desk. Desk offset shifts the model so the measured Z matches the gripper. A move that is already below the limit is allowed when it does not go lower than the arm is now.
          </p>
        </section>

        <section className="panel joints">
          <div className="panel-title">
            <h2>Cartesian diagnostic</h2>
            <p>
              Robot base and table share +Z up. The controlled point is the gripper frame, not the camera. Requested is the key. Predicted is forward kinematics of the inverse-kinematics joints. Actual is forward kinematics of the encoders after the move.
            </p>
          </div>
          {state.diagnostic == null ? (
            <p className="meta">No Cartesian command yet.</p>
          ) : (
            <>
              <p className={`diagnosis ${state.diagnostic.source}`}>{state.diagnostic.explanation}</p>
              <dl className="pose">
                <div>
                  <dt>Requested</dt>
                  <dd>{mm(state.diagnostic.requested_mm)}</dd>
                </div>
                <div>
                  <dt>Target</dt>
                  <dd>{mm(state.diagnostic.target_mm)}</dd>
                </div>
                <div>
                  <dt>Predicted move</dt>
                  <dd>{mm(state.diagnostic.predicted_delta_mm)}</dd>
                </div>
                <div>
                  <dt>Actual move</dt>
                  <dd>{mm(state.diagnostic.actual_delta_mm)}</dd>
                </div>
                <div>
                  <dt>Cross-axis</dt>
                  <dd>{numberText(state.diagnostic.cross_axis_mm, 1)} mm</dd>
                </div>
                <div>
                  <dt>Execution error</dt>
                  <dd>{numberText(state.diagnostic.execution_error_mm, 1)} mm</dd>
                </div>
              </dl>
            </>
          )}
        </section>

        <section className="panel joints">
          <div className="panel-title">
            <h2>Joints</h2>
            <p>Arm values are degrees. The gripper uses LeRobot’s 0–100 scale, where 0 is closed and 100 is open. Ranges follow this arm’s calibration, held 0.3° inside the encoder endpoints.</p>
          </div>
          <table>
            <thead>
              <tr>
                <th>Joint</th>
                <th>Measured</th>
                <th>Target</th>
                <th>Error</th>
                <th>Range</th>
                <th>State</th>
                <th>Manual</th>
              </tr>
            </thead>
            <tbody>
              {JOINTS.map((name) => {
                const joint = state.joints[name];
                const unit = name === "gripper" ? "" : "°";
                const sliderValue = dragging === name ? draftJoints[name] : joint?.measured;
                return (
                  <tr key={name}>
                    <td>{JOINT_LABELS[name]}</td>
                    <td>{numberText(joint?.measured)}{unit}</td>
                    <td>{numberText(joint?.target)}{unit}</td>
                    <td>{numberText(joint?.error)}{unit}</td>
                    <td>{numberText(joint?.min)} to {numberText(joint?.max)}{unit}</td>
                    <td>{joint?.measured == null ? "—" : joint.moving ? "Moving" : "Holding"}</td>
                    <td>
                      <input
                        type="range"
                        min={joint?.min ?? 0}
                        max={joint?.max ?? 1}
                        step={0.1}
                        disabled={!jointOn || state.busy || sliderValue == null}
                        value={sliderValue ?? 0}
                        onPointerDown={() => {
                          setDragging(name);
                          setDraftJoints((current) => ({ ...current, [name]: joint?.measured ?? 0 }));
                        }}
                        onChange={(event) => {
                          const value = Number(event.target.value);
                          setDraftJoints((current) => ({ ...current, [name]: value }));
                        }}
                        onPointerUp={() => {
                          const value = draftJoints[name];
                          setDragging(null);
                          if (value != null) {
                            void run("/api/joint", { joint: name, position: value });
                          }
                        }}
                      />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </section>
      </main>
      <footer>
        Software stop does not cut motor power. Keep a physical cutoff within reach. Closing this page leaves torque in its current state so a raised arm does not drop.
      </footer>
    </div>
  );
}
