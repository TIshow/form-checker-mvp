/**
 * 3D骨格の画面。compare.js が、映像と並べる3Dの枠に使う。
 *
 * 関節は、見る座標（上が +Y、床が 0）で受け取る。直すのは書き出す側（pipeline/side_by_side.py）。
 */
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

/** SMPL 24関節の骨（子, 親） */
export const BONES = [[1,0],[2,0],[3,0],[4,1],[5,2],[6,3],[7,4],[8,5],[9,6],[10,7],
  [11,8],[12,9],[13,9],[14,9],[15,12],[16,13],[17,14],[18,16],[19,17],
  [20,18],[21,19],[22,20],[23,21]];

/**
 * 1画面ぶんの骨格ビューを作る。`scene` に、体の表面や床を足せる。
 *
 * @param host  描画先の要素。大きさはCSSで決める
 * @param color 関節の色
 * @param fov   画角（縦、度）
 */
export function createPane(host, color, fov) {
  const size = () => [host.clientWidth || 380, host.clientHeight || 400];
  let [W, H] = size();

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0a0e0c);
  const camera = new THREE.PerspectiveCamera(fov, W / H, 0.01, 100);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  // 第3引数 false が要点。true だと three がキャンバスに px 幅をインラインで
  // 書き込み、それがグリッド列を押し広げ、次のフレームでさらに広がる、という
  // 増幅ループになる。表示サイズはCSS（100%）に任せ、解像度だけ倍率を掛ける。
  renderer.setSize(W, H, false);
  renderer.setPixelRatio(devicePixelRatio);
  host.appendChild(renderer.domElement);
  const controls = new OrbitControls(camera, renderer.domElement);

  scene.add(new THREE.HemisphereLight(0xffffff, 0x444444, 1.2));
  const key = new THREE.DirectionalLight(0xffffff, 1.0);
  key.position.set(2, 3, 2);
  scene.add(key, new THREE.GridHelper(4, 8, 0x333a44, 0x222831));

  const skel = new THREE.Group();
  scene.add(skel);
  // 線（LineSegments）は太さを変えられず、細かい画面では見えないので、細い円柱で描く
  const bones = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.011, 0.011, 1, 10),
    new THREE.MeshBasicMaterial({ color: 0x9db2cc }), BONES.length);
  bones.frustumCulled = false;
  const ball = new THREE.SphereGeometry(0.023, 10, 10), paint = new THREE.MeshBasicMaterial({ color });
  const spheres = Array.from({ length: BONES.length + 1 }, () => new THREE.Mesh(ball, paint));
  skel.add(bones, ...spheres);
  const [from, to, way, mid] = Array.from({ length: 4 }, () => new THREE.Vector3());
  const spin = new THREE.Quaternion(), long = new THREE.Vector3(1, 1, 1), at = new THREE.Matrix4(), UP = new THREE.Vector3(0, 1, 0);

  /** J は1コマぶんの関節 [[x, y, z], …]。その形にする */
  function setFrame(J) {
    spheres.forEach((s, j) => s.position.set(...J[j]));
    BONES.forEach(([a, b], i) => {
      from.fromArray(J[a]); to.fromArray(J[b]);
      way.subVectors(to, from);
      long.y = way.length() || 1e-6;
      spin.setFromUnitVectors(UP, way.divideScalar(long.y));
      bones.setMatrixAt(i, at.compose(mid.addVectors(from, to).multiplyScalar(0.5), spin, long));
    });
    bones.instanceMatrix.needsUpdate = true;
  }

  function syncSize() {
    const [w, h] = size();
    if (w === W && h === H) return;
    [W, H] = [w, h];
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  }

  return {
    scene, camera, controls, renderer, skel, setFrame,
    render: () => { syncSize(); controls.update(); renderer.render(scene, camera); },
    setOrbit: (on) => { controls.enabled = on; },
  };
}

/** 複数の画面でカメラを連動させる。揃っていないと、形の違いが分からない */
export function linkCameras(panes) {
  let syncing = false;
  for (const src of panes) {
    src.controls.addEventListener("change", () => {
      if (syncing) return;
      syncing = true;
      for (const dst of panes) {
        if (dst === src) continue;
        dst.camera.position.copy(src.camera.position);
        dst.controls.target.copy(src.controls.target);
      }
      syncing = false;
    });
  }
}
