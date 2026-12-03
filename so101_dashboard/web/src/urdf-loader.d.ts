declare module "urdf-loader" {
  import { LoadingManager, Object3D } from "three";

  export default class URDFLoader {
    manager: LoadingManager;
    constructor(manager?: LoadingManager);
    load(
      url: string,
      onLoad: (robot: URDFRobot) => void,
      onProgress?: (event: ProgressEvent) => void,
      onError?: (error: unknown) => void,
    ): void;
  }

  export class URDFRobot extends Object3D {
    setJointValue(joint: string, value: number): boolean;
  }
}
