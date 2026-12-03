import { OrbitControls } from "@react-three/drei";
import { Canvas } from "@react-three/fiber";
import { useEffect, useState } from "react";
import URDFLoader, { URDFRobot } from "urdf-loader";
import type { DashboardState } from "./api";

function ArmModel({ jointRad }: { jointRad: DashboardState["joint_rad"] }) {
  const [robot, setRobot] = useState<URDFRobot | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const loader = new URDFLoader();
    loader.load(
      "/robot/so101_new_calib.urdf",
      (loaded) => setRobot(loaded),
      undefined,
      () => setError("The robot model failed to load."),
    );
  }, []);

  useEffect(() => {
    if (!robot) {
      return;
    }
    for (const [name, value] of Object.entries(jointRad)) {
      if (typeof value === "number") {
        robot.setJointValue(name, value);
      }
    }
  }, [robot, jointRad]);

  if (error) {
    return null;
  }
  if (!robot) {
    return null;
  }
  return <primitive object={robot} />;
}

export function RobotScene({
  state,
  hasMeasurement,
}: {
  state: DashboardState;
  hasMeasurement: boolean;
}) {
  const actual = state.actual_ee;
  const target = state.target_ee;
  return (
    <Canvas camera={{ position: [0.75, 0.42, 0.55], fov: 40 }}>
      <color attach="background" args={["#eceae4"]} />
      <ambientLight intensity={0.75} />
      <directionalLight position={[0.8, 1.4, 0.6]} intensity={1.3} />
      <gridHelper args={[1, 10, "#8d8d8d", "#c9c6be"]} />
      <group rotation={[-Math.PI / 2, 0, 0]}>
        <axesHelper args={[0.16]} />
        {hasMeasurement && <ArmModel jointRad={state.joint_rad} />}
        <mesh position={[0.15, 0, state.min_height_m - (state.height_offset_m ?? 0)]}>
          <planeGeometry args={[0.7, 0.7]} />
          <meshStandardMaterial color="#b94a48" transparent opacity={0.18} />
        </mesh>
        {hasMeasurement && actual && (
          <mesh position={[actual.x, actual.y, actual.z]}>
            <sphereGeometry args={[0.008, 20, 20]} />
            <meshStandardMaterial color="#1f6f5b" />
          </mesh>
        )}
        {hasMeasurement && target && (
          <mesh position={[target.x, target.y, target.z]}>
            <sphereGeometry args={[0.012, 20, 20]} />
            <meshStandardMaterial color="#d4552a" />
          </mesh>
        )}
      </group>
      <OrbitControls makeDefault target={[0.12, 0.08, 0]} />
    </Canvas>
  );
}
