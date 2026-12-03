export type JointName =
  | "shoulder_pan"
  | "shoulder_lift"
  | "elbow_flex"
  | "wrist_flex"
  | "wrist_roll"
  | "gripper";

export type JointState = {
  measured: number | null;
  target: number | null;
  min: number;
  max: number;
  moving: boolean;
  error: number | null;
};

export type Vec3 = { x: number; y: number; z: number };

export type MotionDiagnostic = {
  source: "moving" | "match" | "execution" | "rejected" | string;
  explanation: string;
  requested_mm: Vec3;
  start_mm: Vec3;
  target_mm: Vec3;
  predicted_mm: Vec3 | null;
  predicted_delta_mm: Vec3 | null;
  actual_mm: Vec3 | null;
  actual_delta_mm: Vec3 | null;
  joints_before: Partial<Record<JointName, number>>;
  joints_ik: Partial<Record<JointName, number>> | null;
  joints_after: Partial<Record<JointName, number>> | null;
  orientation_change_deg: number | null;
  position_error_mm: number | null;
  cross_axis_mm: number | null;
  execution_error_mm: number | null;
};

export type DashboardState = {
  connected: boolean;
  estop: boolean;
  mode: "monitor" | "cartesian" | "joint";
  control_enabled: boolean;
  torque_enabled: boolean;
  busy: boolean;
  message: string;
  joints: Partial<Record<JointName, JointState>>;
  joint_rad: Partial<Record<JointName, number>>;
  actual_ee: Vec3 | null;
  target_ee: Vec3 | null;
  increment_m: number;
  speed_deg_s: number;
  min_height_m: number;
  height_offset_m: number;
  lowest_m: number | null;
  diagnostic: MotionDiagnostic | null;
};

export type CameraFrame = {
  connected: boolean;
  fps: number;
  latency_ms: number | null;
  error?: string | null;
  jpeg_b64?: string;
};

export const JOINTS: JointName[] = [
  "shoulder_pan",
  "shoulder_lift",
  "elbow_flex",
  "wrist_flex",
  "wrist_roll",
  "gripper",
];

export const EMPTY_STATE: DashboardState = {
  connected: false,
  estop: false,
  mode: "monitor",
  control_enabled: false,
  torque_enabled: false,
  busy: false,
  message: "Waiting for the robot process.",
  joints: {},
  joint_rad: {},
  actual_ee: null,
  target_ee: null,
  increment_m: 0.01,
  speed_deg_s: 8,
  min_height_m: 0,
  height_offset_m: 0.019,
  lowest_m: null,
  diagnostic: null,
};

export async function postCommand(path: string, body?: unknown): Promise<string | null> {
  const response = await fetch(path, {
    method: "POST",
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  const payload = (await response.json()) as { ok?: boolean; error?: string };
  if (!response.ok || payload.ok === false) {
    return payload.error || `Request failed (${response.status}).`;
  }
  return null;
}
