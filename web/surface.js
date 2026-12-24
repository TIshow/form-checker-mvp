/**
 * 体の表面（ポリゴン）を描く。tools/compare_lesson.py が書き出したもので、形は SAM 3D Body、位置は記録した関節に合わせてある。
 *
 * 頂点の並びはどのクリップでも同じなので、面と「打つ腕」の印は1回だけ読む。
 * 体は灰色、打つ腕だけに色を付ける。どちらの腕で打っているかを、向きを変えても見失わないため。
 */
import * as THREE from "three";

const BODY = 0xb4beb9;

/**
 * @param faces 面の頂点番号 (Uint16Array)
 * @param arm   頂点ごとの、打つ腕らしさ 0〜255 (Uint8Array)
 * @param color 打つ腕の色
 */
export function createSurface(faces, arm, color) {
  const n = arm.length;
  const [pos, nor, col] = [0, 1, 2].map(() => new Float32Array(n * 3));
  const body = new THREE.Color(BODY), limb = new THREE.Color(color), c = new THREE.Color();
  for (let i = 0; i < n; i++) c.lerpColors(body, limb, arm[i] / 255).toArray(col, i * 3);

  const geo = new THREE.BufferGeometry();
  geo.setIndex(new THREE.BufferAttribute(faces, 1));
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("normal", new THREE.BufferAttribute(nor, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
  const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.72 }));
  mesh.frustumCulled = false;       // 頂点を毎コマ書き換えるので、最初の形で「画面の外」と判定させない

  /** points は全コマぶんの頂点（Int16Array、0.1mm 刻み）。f コマ目の形にする */
  function setFrame(points, f) {
    const from = f * n * 3;
    for (let i = 0; i < n * 3; i++) pos[i] = points[from + i] * 1e-4;
    nor.fill(0);
    // 頂点の法線 = まわりの面の法線の和。three の computeVertexNormals は、この大きさだと1コマに数ms掛かる
    for (let i = 0; i < faces.length; i += 3) {
      const a = faces[i] * 3, b = faces[i + 1] * 3, d = faces[i + 2] * 3;
      const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2];
      const vx = pos[d] - pos[a], vy = pos[d + 1] - pos[a + 1], vz = pos[d + 2] - pos[a + 2];
      const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
      nor[a] += x; nor[a + 1] += y; nor[a + 2] += z;
      nor[b] += x; nor[b + 1] += y; nor[b + 2] += z;
      nor[d] += x; nor[d + 1] += y; nor[d + 2] += z;
    }
    geo.attributes.position.needsUpdate = geo.attributes.normal.needsUpdate = true;   // 長さは描くときに揃う
  }
  return { mesh, setFrame };
}
