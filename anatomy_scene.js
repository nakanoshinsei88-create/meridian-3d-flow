/**
 * anatomy_scene.js
 * Three.js 12経脈 体内流注 3Dモデル — 人体シルエット・臓腑・三焦・ポストプロセス(Bloom)構築モジュール
 *
 * 座標基準（meridians_data.js と完全共有）:
 * - 解剖学的正位（手のひらを前: +Z）
 * - 原点 (0, 0, 0) = 骨盤中心
 * - +Y = 頭側 / +Z = 腹側(前) / +X = 身体の左側
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { BODY_PROPORTIONS, ORGAN_ANCHORS, CAMERA_PRESETS } from './meridians_data.js';

// ============================================================================
// カスタムジオメトリ生成ヘルパー
// ============================================================================

/**
 * 断面プロファイル配列から滑らかなロフト体（体幹・頸部など）を生成する
 * @param {Array<{y:number, rx:number, rzFront:number, rzBack:number, cx?:number, cz?:number, spineGroove?:number}>} rings
 * @param {number} radialSegments
 * @returns {THREE.BufferGeometry}
 */
function createLoftedBodyGeometry(rings, radialSegments = 44) {
  const positions = [];
  const uvs = [];
  const indices = [];

  const ringCount = rings.length;
  const cols = radialSegments + 1;

  for (let r = 0; r < ringCount; r++) {
    const ring = rings[r];
    const v = r / (ringCount - 1);
    const cx = ring.cx || 0;
    const cz = ring.cz || 0;
    const spineGroove = ring.spineGroove || 0;
    const pecFullness = ring.pecFullness || 0;
    const backFullness = ring.backFullness || 0;
    const sternumDip = ring.sternumDip || 0;
    const frontFlat = ring.frontFlat || 0;

    for (let s = 0; s <= radialSegments; s++) {
      const u = s / radialSegments;
      const theta = u * Math.PI * 2;
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);

      const x = cx + ring.rx * cosT;
      const rz = sinT >= 0 ? ring.rzFront : ring.rzBack;
      let z = cz + rz * sinT;

      // 前面：大胸筋・鎖骨下・腹部の自然な立体丸みと胸骨正中溝
      if (sinT > 0.15) {
        const frontW = Math.pow((sinT - 0.15) / 0.85, 1.4);
        if (pecFullness > 0) {
          const lobe = Math.sin(Math.min(1, Math.abs(cosT) / 0.78) * Math.PI);
          z += pecFullness * lobe * frontW;
        }
        if (sternumDip > 0 && Math.abs(cosT) < 0.35) {
          const centerW = Math.pow(1 - Math.abs(cosT) / 0.35, 2);
          z -= sternumDip * centerW * frontW;
        }
        if (frontFlat > 0) {
          z -= frontFlat * Math.pow(sinT, 3);
        }
      }

      // 背面：肩甲骨・臀部の左右膨隆と脊柱正中溝
      if (sinT < -0.15) {
        const backW = Math.pow((-sinT - 0.15) / 0.85, 1.3);
        if (backFullness > 0) {
          const lobe = Math.sin(Math.min(1, Math.abs(cosT) / 0.82) * Math.PI);
          z -= backFullness * lobe * backW;
        }
        if (sinT < -0.45 && spineGroove > 0) {
          const grooveW = Math.pow((-sinT - 0.45) / 0.55, 2) * Math.pow(Math.max(0, 1 - Math.abs(cosT) / 0.38), 1.6);
          z += spineGroove * grooveW;
        }
      }

      positions.push(x, ring.y, z);
      uvs.push(u, v);
    }
  }

  for (let r = 0; r < ringCount - 1; r++) {
    for (let s = 0; s < radialSegments; s++) {
      const a = r * cols + s;
      const b = (r + 1) * cols + s;
      const c = (r + 1) * cols + (s + 1);
      const d = r * cols + (s + 1);

      indices.push(a, b, d);
      indices.push(b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * 中心曲線と可変半径（または [rx, rz] 関数）から捩れのないテーパーチューブを生成
 * @param {Array<[number, number, number]>} controlPoints
 * @param {(t:number) => number|[number,number]} radiusAccessor
 * @param {number} tubularSegments
 * @param {number} radialSegments
 * @param {boolean} capEnds
 * @returns {THREE.BufferGeometry}
 */
function createTaperedTubeGeometry(
  controlPoints,
  radiusAccessor,
  tubularSegments = 28,
  radialSegments = 18,
  capEnds = true
) {
  const curve = new THREE.CatmullRomCurve3(
    controlPoints.map((p) => new THREE.Vector3(p[0], p[1], p[2])),
    false,
    'catmullrom',
    0.5
  );

  const positions = [];
  const uvs = [];
  const indices = [];

  // Parallel-transport frames で捻じれを抑制
  const tangents = [];
  const normals = [];
  const binormals = [];

  for (let i = 0; i <= tubularSegments; i++) {
    const t = i / tubularSegments;
    tangents.push(curve.getTangentAt(t).normalize());
  }

  // 初期法線はZまたはXと外積を取り安定化
  const initDir = Math.abs(tangents[0].z) < 0.9
    ? new THREE.Vector3(0, 0, 1)
    : new THREE.Vector3(1, 0, 0);
  const n0 = new THREE.Vector3().crossVectors(tangents[0], initDir).normalize();
  const b0 = new THREE.Vector3().crossVectors(tangents[0], n0).normalize();
  normals.push(n0);
  binormals.push(b0);

  for (let i = 1; i <= tubularSegments; i++) {
    const prevT = tangents[i - 1];
    const currT = tangents[i];
    const axis = new THREE.Vector3().crossVectors(prevT, currT);
    const prevN = normals[i - 1].clone();
    if (axis.lengthSq() > 1e-8) {
      axis.normalize();
      const angle = Math.acos(THREE.MathUtils.clamp(prevT.dot(currT), -1, 1));
      prevN.applyAxisAngle(axis, angle);
    }
    prevN.normalize();
    const currB = new THREE.Vector3().crossVectors(currT, prevN).normalize();
    normals.push(prevN);
    binormals.push(currB);
  }

  const cols = radialSegments + 1;
  for (let i = 0; i <= tubularSegments; i++) {
    const t = i / tubularSegments;
    const center = curve.getPointAt(t);
    const rVal = radiusAccessor(t);
    const rx = Array.isArray(rVal) ? rVal[0] : rVal;
    const rz = Array.isArray(rVal) ? rVal[1] : rVal;
    const N = normals[i];
    const B = binormals[i];

    for (let j = 0; j <= radialSegments; j++) {
      const u = j / radialSegments;
      const theta = u * Math.PI * 2;
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);

      const px = center.x + N.x * cosT * rx + B.x * sinT * rz;
      const py = center.y + N.y * cosT * rx + B.y * sinT * rz;
      const pz = center.z + N.z * cosT * rx + B.z * sinT * rz;
      positions.push(px, py, pz);
      uvs.push(u, t);
    }
  }

  for (let i = 0; i < tubularSegments; i++) {
    for (let j = 0; j < radialSegments; j++) {
      const a = i * cols + j;
      const b = (i + 1) * cols + j;
      const c = (i + 1) * cols + (j + 1);
      const d = i * cols + (j + 1);
      indices.push(a, d, b);
      indices.push(b, d, c);
    }
  }

  if (capEnds) {
    const startCenter = curve.getPointAt(0);
    const startCapIdx = positions.length / 3;
    positions.push(startCenter.x, startCenter.y, startCenter.z);
    uvs.push(0.5, 0);
    for (let j = 0; j < radialSegments; j++) {
      indices.push(startCapIdx, j + 1, j);
    }

    const endCenter = curve.getPointAt(1);
    const endCapIdx = positions.length / 3;
    positions.push(endCenter.x, endCenter.y, endCenter.z);
    uvs.push(0.5, 1);
    const lastRingOffset = tubularSegments * cols;
    for (let j = 0; j < radialSegments; j++) {
      indices.push(endCapIdx, lastRingOffset + j, lastRingOffset + j + 1);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * 線形補間ヘルパー（制御配列に沿った値取得）
 */
function sampleStops(stops, t) {
  if (t <= 0) return stops[0];
  if (t >= 1) return stops[stops.length - 1];
  const scaled = t * (stops.length - 1);
  const idx = Math.floor(scaled);
  const frac = scaled - idx;
  const a = stops[idx];
  const b = stops[Math.min(idx + 1, stops.length - 1)];
  if (Array.isArray(a)) {
    return [THREE.MathUtils.lerp(a[0], b[0], frac), THREE.MathUtils.lerp(a[1], b[1], frac)];
  }
  return THREE.MathUtils.lerp(a, b, frac);
}

/**
 * 滑らかな1次元 Catmull-Rom 補間（臓腑輪郭の折れ目・角張りを解消）
 */
function sampleSmoothStops(stops, t) {
  const n = stops.length;
  if (t <= 0) return stops[0];
  if (t >= 1) return stops[n - 1];
  const s = t * (n - 1);
  const i = Math.min(Math.floor(s), n - 2);
  const f = s - i;
  const p0 = stops[Math.max(0, i - 1)];
  const p1 = stops[i];
  const p2 = stops[i + 1];
  const p3 = stops[Math.min(n - 1, i + 2)];
  const f2 = f * f;
  const f3 = f2 * f;
  return 0.5 * (
    2 * p1 +
    (-p0 + p2) * f +
    (2 * p0 - 5 * p1 + 4 * p2 - p3) * f2 +
    (-p0 + 3 * p1 - 3 * p2 + p3) * f3
  );
}

// ============================================================================
// ガラス／レントゲン調 半透明人体シルエット構築
// ============================================================================

function createSilhouetteShaderMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: {
      uBaseColor: { value: new THREE.Color(0x0d2238) },
      uShadeColor: { value: new THREE.Color(0x1f496e) },
      uRimColor: { value: new THREE.Color(0x5eead4) },
      uOpacity: { value: 0.12 },
      uRimStrength: { value: 0.48 },
      uRimPower: { value: 2.45 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vWorldNormal;
      varying vec3 vViewDir;

      void main() {
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        vViewDir = normalize(cameraPosition - worldPos.xyz);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uBaseColor;
      uniform vec3 uShadeColor;
      uniform vec3 uRimColor;
      uniform float uOpacity;
      uniform float uRimStrength;
      uniform float uRimPower;

      varying vec3 vWorldNormal;
      varying vec3 vViewDir;

      void main() {
        vec3 n = normalize(vWorldNormal);
        vec3 v = normalize(vViewDir);
        float ndotv = abs(dot(n, v));
        float fresnel = pow(clamp(1.0 - ndotv, 0.0, 1.0), uRimPower);

        // 解剖学的な起伏（胸郭・鎖骨・肩・四肢の陰影）を柔らかく表現
        vec3 keyDir = normalize(vec3(0.45, 0.65, 0.62));
        float diff = clamp(dot(n, keyDir) * 0.5 + 0.5, 0.0, 1.0);
        vec3 bodyColor = mix(uBaseColor, uShadeColor, pow(diff, 1.5) * 0.85);
        vec3 color = mix(bodyColor, uRimColor, clamp(fresnel * 0.92, 0.0, 0.82));

        // Bloom 閾値を超えない落ち着いた輝度に抑える
        color = min(color, vec3(0.68));
        float alpha = clamp(uOpacity + fresnel * uRimStrength + diff * uOpacity * 0.25, 0.0, 0.72);

        gl_FragColor = vec4(color, alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
  });
}

function buildHumanSilhouette(xrayMat) {
  const group = new THREE.Group();
  group.name = 'human-silhouette';

  // 1. 体幹（骨盤底 y=-0.068 〜 上頸部 y=0.692）高解像度アナトミーロフト
  const torsoRings = [
    { y: -0.068, rx: 0.114, rzFront: 0.072, rzBack: 0.088, spineGroove: 0.010, backFullness: 0.010 },
    { y: -0.025, rx: 0.148, rzFront: 0.088, rzBack: 0.102, spineGroove: 0.014, backFullness: 0.014 },
    { y: 0.020, rx: 0.156, rzFront: 0.095, rzBack: 0.098, spineGroove: 0.014, backFullness: 0.010 },
    { y: 0.075, rx: 0.146, rzFront: 0.099, rzBack: 0.090, spineGroove: 0.014 },
    { y: 0.135, rx: 0.137, rzFront: 0.106, rzBack: 0.085, spineGroove: 0.015 },
    { y: 0.195, rx: 0.133, rzFront: 0.108, rzBack: 0.084, spineGroove: 0.016, sternumDip: 0.004 },
    { y: 0.255, rx: 0.139, rzFront: 0.110, rzBack: 0.087, spineGroove: 0.015, sternumDip: 0.005 },
    { y: 0.315, rx: 0.147, rzFront: 0.112, rzBack: 0.092, spineGroove: 0.014, sternumDip: 0.006 },
    { y: 0.375, rx: 0.155, rzFront: 0.113, rzBack: 0.096, spineGroove: 0.013, pecFullness: 0.009, sternumDip: 0.007, backFullness: 0.006 },
    { y: 0.435, rx: 0.163, rzFront: 0.114, rzBack: 0.099, spineGroove: 0.012, pecFullness: 0.012, sternumDip: 0.008, backFullness: 0.009 },
    { y: 0.485, rx: 0.168, rzFront: 0.103, rzBack: 0.098, spineGroove: 0.011, pecFullness: 0.007, sternumDip: 0.006, backFullness: 0.009 },
    { y: 0.530, rx: 0.166, rzFront: 0.084, rzBack: 0.090, spineGroove: 0.009, sternumDip: 0.005, backFullness: 0.005 },
    { y: 0.562, rx: 0.140, rzFront: 0.066, rzBack: 0.078, spineGroove: 0.007 },
    { y: 0.588, rx: 0.088, rzFront: 0.056, rzBack: 0.064, cz: 0.002, spineGroove: 0.005 },
    { y: 0.612, rx: 0.058, rzFront: 0.053, rzBack: 0.056, cz: 0.004, spineGroove: 0.004 },
    { y: 0.652, rx: 0.053, rzFront: 0.051, rzBack: 0.053, cz: 0.006 },
    { y: 0.692, rx: 0.050, rzFront: 0.051, rzBack: 0.053, cz: 0.008 },
  ];
  const torsoMesh = new THREE.Mesh(createLoftedBodyGeometry(torsoRings, 52), xrayMat);
  torsoMesh.name = 'silhouette-torso';
  group.add(torsoMesh);

  // 2. 頭部・顔面輪郭・鼻梁・両耳（y=0.684 〜 0.900）
  const headRings = [
    { y: 0.684, rx: 0.044, rzFront: 0.066, rzBack: 0.050, cz: 0.012 },
    { y: 0.706, rx: 0.053, rzFront: 0.079, rzBack: 0.058, cz: 0.010 }, // オトガイ・下顎
    { y: 0.732, rx: 0.062, rzFront: 0.087, rzBack: 0.065, cz: 0.007 }, // 口唇・頬下部
    { y: 0.762, rx: 0.069, rzFront: 0.090, rzBack: 0.072, cz: 0.004 }, // 頬骨・眼窩下
    { y: 0.790, rx: 0.072, rzFront: 0.091, rzBack: 0.076, cz: 0.002 }, // 眉弓・眼窩上
    { y: 0.822, rx: 0.074, rzFront: 0.088, rzBack: 0.079, cz: 0.000 }, // 前頭・側頭
    { y: 0.856, rx: 0.067, rzFront: 0.079, rzBack: 0.074, cz: -0.002 },
    { y: 0.884, rx: 0.048, rzFront: 0.057, rzBack: 0.055, cz: -0.002 },
    { y: 0.900, rx: 0.012, rzFront: 0.014, rzBack: 0.014, cz: 0.000 },
  ];
  const headMesh = new THREE.Mesh(createLoftedBodyGeometry(headRings, 44), xrayMat);
  headMesh.name = 'silhouette-head';
  group.add(headMesh);

  // 鼻梁（滑らかな立体テーパー造形）
  const noseGeo = createTaperedTubeGeometry(
    [
      [0, 0.784, 0.086],
      [0, 0.766, 0.096],
      [0, 0.748, 0.102],
      [0, 0.740, 0.094],
    ],
    (t) => sampleStops([[0.007, 0.006], [0.0085, 0.008], [0.0105, 0.0085], [0.006, 0.005]], t),
    12,
    12,
    true
  );
  const noseMesh = new THREE.Mesh(noseGeo, xrayMat);
  noseMesh.name = 'silhouette-nose';
  group.add(noseMesh);

  for (const side of [1, -1]) {
    const ear = new THREE.Mesh(new THREE.SphereGeometry(0.017, 14, 12), xrayMat);
    ear.scale.set(0.38, 1.42, 0.82);
    ear.position.set(side * 0.074, 0.770, -0.006);
    ear.rotation.z = side * -0.10;
    group.add(ear);
  }

  // 3. 左右上肢（三角筋・上腕・肘・前腕・手掌・母指球・5指 — 解剖学的正位: 手掌は+Z向き）
  for (const side of [1, -1]) {
    // 肩峰〜三角筋の自然な接続ボリューム
    const deltoid = new THREE.Mesh(new THREE.SphereGeometry(0.050, 18, 14), xrayMat);
    deltoid.scale.set(0.96, 1.12, 0.88);
    deltoid.position.set(side * 0.178, 0.502, 0.004);
    deltoid.rotation.z = side * -0.25;
    group.add(deltoid);

    const armPoints = [
      [side * 0.168, 0.514, 0.005], // 肩峰・三角筋上部
      [side * 0.206, 0.455, 0.010], // 三角筋遠位
      [side * 0.238, 0.375, 0.015], // 上腕二頭筋・三頭筋腹
      [side * 0.266, 0.285, 0.017], // 上腕遠位
      [side * 0.285, 0.220, 0.018], // 肘関節
      [side * 0.298, 0.155, 0.019], // 前腕近位膨隆（腕橈骨筋）
      [side * 0.308, 0.075, 0.021], // 前腕遠位
      [side * 0.315, -0.015, 0.022], // 手関節
    ];
    const armRadii = [
      [0.045, 0.043],
      [0.041, 0.040],
      [0.039, 0.038],
      [0.034, 0.033],
      [0.031, 0.029],
      [0.034, 0.029],
      [0.027, 0.022],
      [0.025, 0.016],
    ];
    const armMesh = new THREE.Mesh(
      createTaperedTubeGeometry(armPoints, (t) => sampleStops(armRadii, t), 36, 22, true),
      xrayMat
    );
    armMesh.name = `silhouette-arm-${side > 0 ? 'L' : 'R'}`;
    group.add(armMesh);

    // 手掌（解剖学的正位: 扁平で +Z 側に手のひら）
    const palmGeo = createTaperedTubeGeometry(
      [
        [side * 0.315, -0.015, 0.022],
        [side * 0.315, -0.055, 0.024],
        [side * 0.312, -0.095, 0.026],
      ],
      (t) => sampleStops([[0.026, 0.015], [0.039, 0.013], [0.042, 0.011]], t),
      12,
      18,
      true
    );
    group.add(new THREE.Mesh(palmGeo, xrayMat));

    // 母指球（肺経の走行ランドマーク）
    const thenar = new THREE.Mesh(new THREE.SphereGeometry(0.015, 12, 10), xrayMat);
    thenar.scale.set(0.85, 1.35, 0.72);
    thenar.position.set(side * 0.336, -0.054, 0.030);
    group.add(thenar);

    // 5本の指（肺経=母指、大腸経=示指、心包経=中指、三焦経=薬指、心・小腸経=小指）
    const digits = [
      { pts: [[side * 0.348, -0.042, 0.026], [side * 0.372, -0.072, 0.034], [side * 0.390, -0.102, 0.040]], r: [0.011, 0.0075] },
      { pts: [[side * 0.348, -0.092, 0.026], [side * 0.352, -0.132, 0.028], [side * 0.355, -0.172, 0.030]], r: [0.0094, 0.0066] },
      { pts: [[side * 0.322, -0.096, 0.026], [side * 0.324, -0.145, 0.028], [side * 0.325, -0.192, 0.030]], r: [0.0098, 0.0068] },
      { pts: [[side * 0.296, -0.094, 0.025], [side * 0.296, -0.136, 0.027], [side * 0.295, -0.176, 0.028]], r: [0.0090, 0.0064] },
      { pts: [[side * 0.274, -0.088, 0.024], [side * 0.272, -0.124, 0.026], [side * 0.270, -0.156, 0.028]], r: [0.0082, 0.0058] },
    ];
    for (const d of digits) {
      const digitGeo = createTaperedTubeGeometry(
        d.pts,
        (t) => THREE.MathUtils.lerp(d.r[0], d.r[1], t),
        10,
        10,
        true
      );
      group.add(new THREE.Mesh(digitGeo, xrayMat));
    }
  }

  // 4. 左右下肢（股関節・大腿四頭筋・膝蓋・腓腹筋・内/外果・足部アーチ）
  for (const side of [1, -1]) {
    const legPoints = [
      [side * 0.110, -0.035, 0.004], // 股関節
      [side * 0.116, -0.150, 0.012], // 大腿近位（四頭筋・ハムストリング）
      [side * 0.116, -0.290, 0.014], // 大腿遠位
      [side * 0.114, -0.440, 0.012], // 膝関節
      [side * 0.112, -0.560, -0.002], // 下腿近位（腓腹筋膨隆）
      [side * 0.109, -0.680, -0.002], // アキレス腱移行部
      [side * 0.105, -0.800, 0.005], // 足関節（内果・外果）
      [side * 0.104, -0.855, 0.010], // 足背付け根
    ];
    const legRadii = [
      [0.070, 0.072],
      [0.066, 0.068],
      [0.056, 0.056],
      [0.047, 0.048],
      [0.048, 0.054],
      [0.037, 0.041],
      [0.031, 0.033],
      [0.033, 0.038],
    ];
    const legMesh = new THREE.Mesh(
      createTaperedTubeGeometry(legPoints, (t) => sampleStops(legRadii, t), 40, 22, true),
      xrayMat
    );
    legMesh.name = `silhouette-leg-${side > 0 ? 'L' : 'R'}`;
    group.add(legMesh);

    // 膝蓋骨のさりげない前面立体感
    const patella = new THREE.Mesh(new THREE.SphereGeometry(0.022, 12, 10), xrayMat);
    patella.scale.set(0.95, 1.05, 0.55);
    patella.position.set(side * 0.114, -0.435, 0.054);
    group.add(patella);

    // 足部（踵 z=-0.048 〜 足先 z=+0.150、足底 y=-0.88）
    const footGeo = createTaperedTubeGeometry(
      [
        [side * 0.102, -0.852, -0.046], // 踵
        [side * 0.104, -0.850, 0.025],  // 土踏まずアーチ
        [side * 0.104, -0.856, 0.095],  // 中足骨部
        [side * 0.100, -0.865, 0.148],  // 足趾先端
      ],
      (t) => sampleStops([[0.025, 0.031], [0.024, 0.037], [0.019, 0.047], [0.013, 0.046]], t),
      16,
      16,
      true
    );
    group.add(new THREE.Mesh(footGeo, xrayMat));
  }

  // 5. 解剖学骨格リファレンス（レントゲン調の脊椎・胸郭・鎖骨・骨盤ガイド）
  //    流注・臓腑を邪魔しない極薄ラインで解剖学図譜のリアリティと位置指標を両立
  const spineMat = new THREE.MeshBasicMaterial({
    color: 0x7dd3fc,
    transparent: true,
    opacity: 0.16,
    depthWrite: false,
  });

  // 5a. 脊柱主軸＋椎体リング（大椎〜仙骨の指標）
  const spineCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0.695, -0.014),
    new THREE.Vector3(0, 0.595, -0.042), // C7（大椎付近）
    new THREE.Vector3(0, 0.440, -0.062), // 胸椎後弯
    new THREE.Vector3(0, 0.230, -0.046), // 腰椎前弯
    new THREE.Vector3(0, 0.040, -0.048),
    new THREE.Vector3(0, -0.055, -0.056), // 仙骨
  ]);
  const spineMesh = new THREE.Mesh(new THREE.TubeGeometry(spineCurve, 34, 0.0042, 8, false), spineMat);
  spineMesh.name = 'silhouette-spine-axis';
  group.add(spineMesh);

  const vertebraCount = 20;
  for (let i = 1; i < vertebraCount; i++) {
    const t = i / vertebraCount;
    const p = spineCurve.getPointAt(t);
    const r = THREE.MathUtils.lerp(0.009, 0.014, t);
    const disc = new THREE.Mesh(new THREE.TorusGeometry(r, 0.0014, 6, 14), spineMat);
    disc.position.copy(p);
    disc.rotation.x = Math.PI / 2;
    group.add(disc);
  }

  // 5b. 胸骨（胸骨柄〜胸骨体〜剣状突起）
  const sternumCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0.542, 0.062),
    new THREE.Vector3(0, 0.465, 0.094),
    new THREE.Vector3(0, 0.370, 0.098),
    new THREE.Vector3(0, 0.335, 0.092),
  ]);
  group.add(new THREE.Mesh(new THREE.TubeGeometry(sternumCurve, 16, 0.0055, 8, false), spineMat));

  // 5c. 左右鎖骨（大鎖骨上窩のランドマーク）
  for (const side of [1, -1]) {
    const clavicleCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(side * 0.012, 0.545, 0.062),
      new THREE.Vector3(side * 0.068, 0.554, 0.064),
      new THREE.Vector3(side * 0.125, 0.548, 0.036),
      new THREE.Vector3(side * 0.165, 0.532, 0.006),
    ]);
    group.add(new THREE.Mesh(new THREE.TubeGeometry(clavicleCurve, 18, 0.0032, 8, false), spineMat));
  }

  // 5d. 胸郭・肋骨ケージ（7対の細いレントゲン肋骨アーチ）
  const ribLevels = [
    { yBack: 0.530, yFront: 0.512, rx: 0.126, zFront: 0.072, zBack: -0.056, openFront: false },
    { yBack: 0.495, yFront: 0.474, rx: 0.138, zFront: 0.088, zBack: -0.066, openFront: false },
    { yBack: 0.458, yFront: 0.436, rx: 0.145, zFront: 0.095, zBack: -0.070, openFront: false },
    { yBack: 0.420, yFront: 0.398, rx: 0.147, zFront: 0.097, zBack: -0.070, openFront: false },
    { yBack: 0.382, yFront: 0.362, rx: 0.144, zFront: 0.095, zBack: -0.067, openFront: false },
    { yBack: 0.344, yFront: 0.326, rx: 0.139, zFront: 0.088, zBack: -0.063, openFront: true, frontGapX: 0.038 },
    { yBack: 0.306, yFront: 0.292, rx: 0.132, zFront: 0.076, zBack: -0.058, openFront: true, frontGapX: 0.072 },
  ];
  for (const side of [1, -1]) {
    for (const rib of ribLevels) {
      const endX = rib.openFront ? side * rib.frontGapX : side * 0.008;
      const ribCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(side * 0.014, rib.yBack, rib.zBack),
        new THREE.Vector3(side * rib.rx * 0.72, rib.yBack - 0.006, rib.zBack * 0.78),
        new THREE.Vector3(side * rib.rx, (rib.yBack + rib.yFront) * 0.5, 0.008),
        new THREE.Vector3(side * rib.rx * 0.70, rib.yFront + 0.002, rib.zFront * 0.85),
        new THREE.Vector3(endX, rib.yFront, rib.zFront),
      ]);
      group.add(new THREE.Mesh(new THREE.TubeGeometry(ribCurve, 22, 0.0020, 6, false), spineMat));
    }
  }

  // 5e. 骨盤輪郭（腸骨稜〜恥骨結合：下焦・鼠径部・膀胱の指標）
  for (const side of [1, -1]) {
    const pelvisCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(side * 0.032, 0.035, -0.056),
      new THREE.Vector3(side * 0.118, 0.072, -0.025),
      new THREE.Vector3(side * 0.128, 0.048, 0.034),
      new THREE.Vector3(side * 0.095, -0.025, 0.062),
      new THREE.Vector3(side * 0.015, -0.052, 0.070),
    ]);
    group.add(new THREE.Mesh(new THREE.TubeGeometry(pelvisCurve, 20, 0.0026, 6, false), spineMat));
  }

  return { group, spineMat };
}

// ============================================================================
// 臓腑（Zang-Fu）および抽象部位（心系・目系・三焦）3D造形
// ============================================================================

function makeOrganMaterial(hexColor, options = {}) {
  return new THREE.MeshStandardMaterial({
    color: new THREE.Color(hexColor),
    emissive: new THREE.Color(hexColor),
    emissiveIntensity: options.emissiveIntensity ?? 0.14,
    roughness: options.roughness ?? 0.38,
    metalness: options.metalness ?? 0.08,
    transparent: true,
    opacity: options.opacity ?? 0.72,
    depthWrite: options.depthWrite ?? true,
    side: options.side ?? THREE.FrontSide,
  });
}

function buildOrgansAndZones() {
  const organsGroup = new THREE.Group();
  organsGroup.name = 'organs-group';

  const sanjiaoGroup = new THREE.Group();
  sanjiaoGroup.name = 'sanjiao-group';

  /** @type {Map<string, { id: string, group: THREE.Group, meshes: THREE.Mesh[], materials: THREE.Material[], baseEmissive: number, baseOpacity: number, targetMode: string, currentGlow: number }>} */
  const registry = new Map();

  function registerOrgan(id, group, meshes, opts = {}) {
    const materials = [];
    for (const m of meshes) {
      if (m.material && !materials.includes(m.material)) {
        materials.push(m.material);
      }
    }
    registry.set(id, {
      id,
      group,
      meshes,
      materials,
      baseEmissive: opts.baseEmissive ?? 0.11,
      baseOpacity: opts.baseOpacity ?? 0.72,
      maxOpacity: opts.maxOpacity ?? 0.94,
      passEmissive: opts.passEmissive ?? 0.24,
      luoEmissive: opts.luoEmissive ?? 0.46,
      belongEmissive: opts.belongEmissive ?? 1.32,
      targetMode: 'none',
      targetIntensity: 1.0,
      currentGlow: 0,
    });
  }

  // --------------------------------------------------------------------------
  // 1. 肺 (lungs) — 発光過多を抑えつつ肺葉・心切痕・斜裂を表現
  // --------------------------------------------------------------------------
  {
    const g = new THREE.Group();
    g.name = 'organ-lungs';
    const mat = makeOrganMaterial(0x4c97c2, {
      opacity: 0.36,
      emissiveIntensity: 0.05,
      roughness: 0.52,
      metalness: 0.04,
      depthWrite: false,
    });
    mat.emissive.setHex(0x2b7cb0);

    const fissureMat = makeOrganMaterial(0x1e4e6e, {
      opacity: 0.42,
      emissiveIntensity: 0.04,
      roughness: 0.6,
      depthWrite: false,
    });

    const meshes = [];
    for (const side of [1, -1]) {
      const lobePts = [
        [side * 0.040, 0.526, 0.004], // 肺尖
        [side * 0.066, 0.490, 0.012],
        [side * 0.082, 0.442, 0.015],
        [side * 0.088, 0.395, 0.012],
        [side * 0.084, 0.366, 0.006], // 肺底（横隔面）
      ];
      // 左肺(+X)は心切痕のためやや細め
      const widthScale = side > 0 ? 0.87 : 1.0;
      const lobeGeo = createTaperedTubeGeometry(
        lobePts,
        (t) => {
          const r = sampleStops(
            [
              [0.019, 0.020],
              [0.039, 0.044],
              [0.046, 0.054],
              [0.047, 0.053],
              [0.038, 0.044],
            ],
            t
          );
          return [r[0] * widthScale, r[1]];
        },
        24,
        20,
        true
      );
      const mesh = new THREE.Mesh(lobeGeo, mat);
      g.add(mesh);
      meshes.push(mesh);

      // 肺葉斜裂（oblique fissure）の控えめな解剖学的アクセント
      const fissureCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(side * 0.055, 0.488, -0.026),
        new THREE.Vector3(side * (0.084 + (side < 0 ? 0.040 : 0.034)), 0.442, 0.012),
        new THREE.Vector3(side * 0.068, 0.382, 0.052),
      ]);
      const fissureMesh = new THREE.Mesh(new THREE.TubeGeometry(fissureCurve, 14, 0.0018, 6, false), fissureMat);
      g.add(fissureMesh);
      meshes.push(fissureMesh);
    }
    organsGroup.add(g);
    registerOrgan('lungs', g, meshes, {
      baseEmissive: 0.05,
      baseOpacity: 0.36,
      maxOpacity: 0.54,
      passEmissive: 0.14,
      luoEmissive: 0.24,
      belongEmissive: 0.56,
    });
  }

  // --------------------------------------------------------------------------
  // 2. 心・心系：心臓と大動脈 (heart)
  // --------------------------------------------------------------------------
  {
    const anchor = ORGAN_ANCHORS.heart;
    const g = new THREE.Group();
    g.name = 'organ-heart';
    const heartMat = makeOrganMaterial(anchor.color, { opacity: 0.84, emissiveIntensity: 0.18 });
    const aortaMat = makeOrganMaterial(0xf43f5e, { opacity: 0.78, emissiveIntensity: 0.16 });

    // 心室〜心房（心尖は左前下向き）
    const heartBody = new THREE.Mesh(
      createTaperedTubeGeometry(
        [
          [0.012, 0.458, 0.024],
          [0.025, 0.432, 0.036],
          [0.044, 0.402, 0.048],
        ],
        (t) => sampleStops([[0.028, 0.026], [0.036, 0.034], [0.014, 0.014]], t),
        16,
        16,
        true
      ),
      heartMat
    );
    g.add(heartBody);

    // 上行大動脈 → 大動脈弓 → 胸腹部下行大動脈（心系）
    const aortaCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0.016, 0.452, 0.032),
      new THREE.Vector3(0.010, 0.498, 0.022),
      new THREE.Vector3(0.002, 0.512, 0.004),
      new THREE.Vector3(-0.008, 0.486, -0.018),
      new THREE.Vector3(-0.008, 0.360, -0.028),
      new THREE.Vector3(-0.004, 0.140, -0.022),
    ]);
    const aortaMesh = new THREE.Mesh(new THREE.TubeGeometry(aortaCurve, 40, 0.0095, 12, false), aortaMat);
    g.add(aortaMesh);

    // 頸動脈分岐ヒント（頭頸部への脈管連絡）
    const carotidCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0.006, 0.508, 0.010),
      new THREE.Vector3(0.016, 0.575, 0.015),
      new THREE.Vector3(0.022, 0.650, 0.018),
    ]);
    const carotidMesh = new THREE.Mesh(new THREE.TubeGeometry(carotidCurve, 16, 0.0042, 8, false), aortaMat);
    g.add(carotidMesh);

    organsGroup.add(g);
    registerOrgan('heart', g, [heartBody, aortaMesh, carotidMesh], { baseEmissive: 0.18, baseOpacity: 0.82 });
  }

  // --------------------------------------------------------------------------
  // 3. 心包 (pericardium)
  // --------------------------------------------------------------------------
  {
    const anchor = ORGAN_ANCHORS.pericardium;
    const g = new THREE.Group();
    g.name = 'organ-pericardium';
    const mat = makeOrganMaterial(anchor.color, {
      opacity: 0.24,
      emissiveIntensity: 0.12,
      roughness: 0.22,
      depthWrite: false,
    });
    const sacGeo = new THREE.SphereGeometry(anchor.radius, 24, 18);
    const sacMesh = new THREE.Mesh(sacGeo, mat);
    sacMesh.position.set(anchor.center[0], anchor.center[1], anchor.center[2]);
    sacMesh.scale.set(0.95, 1.06, 0.88);
    g.add(sacMesh);

    const wireMat = makeOrganMaterial(anchor.color, {
      opacity: 0.30,
      emissiveIntensity: 0.20,
      depthWrite: false,
    });
    wireMat.wireframe = true;
    const wireMesh = new THREE.Mesh(new THREE.IcosahedronGeometry(anchor.radius * 1.02, 1), wireMat);
    wireMesh.position.copy(sacMesh.position);
    wireMesh.scale.copy(sacMesh.scale);
    g.add(wireMesh);

    organsGroup.add(g);
    registerOrgan('pericardium', g, [sacMesh, wireMesh], {
      baseEmissive: 0.14,
      baseOpacity: 0.26,
      luoEmissive: 0.72,
      belongEmissive: 1.9,
    });
  }

  // --------------------------------------------------------------------------
  // 4. 横隔膜 (diaphragm)
  // --------------------------------------------------------------------------
  {
    const anchor = ORGAN_ANCHORS.diaphragm;
    const g = new THREE.Group();
    g.name = 'organ-diaphragm';
    const mat = makeOrganMaterial(anchor.color, {
      opacity: 0.32,
      emissiveIntensity: 0.10,
      side: THREE.DoubleSide,
      depthWrite: false,
    });

    const diaGeo = new THREE.SphereGeometry(1, 32, 14, 0, Math.PI * 2, 0, Math.PI * 0.44);
    const pos = diaGeo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      // 右側（x<0, 肝臓上）をわずかに高く、中央腱を少し窪ませる
      const domeBoost = (x < 0 ? 0.012 : 0.005) * Math.sin(Math.abs(x) * Math.PI);
      pos.setXYZ(i, x * 0.136, (y - 0.82) * 0.18 + domeBoost, z * 0.092);
    }
    diaGeo.computeVertexNormals();
    const diaMesh = new THREE.Mesh(diaGeo, mat);
    diaMesh.position.set(anchor.center[0], anchor.center[1], anchor.center[2]);
    g.add(diaMesh);

    organsGroup.add(g);
    registerOrgan('diaphragm', g, [diaMesh], { baseEmissive: 0.10, baseOpacity: 0.32 });
  }

  // --------------------------------------------------------------------------
  // 5. 気管・喉頭 (trachea)
  // --------------------------------------------------------------------------
  {
    const anchor = ORGAN_ANCHORS.trachea;
    const g = new THREE.Group();
    g.name = 'organ-trachea';
    const mat = makeOrganMaterial(anchor.color, { opacity: 0.68, emissiveIntensity: 0.14 });
    const meshes = [];

    // 喉頭＋気管主幹
    const tracheaMesh = new THREE.Mesh(
      createTaperedTubeGeometry(
        [
          [0, 0.635, 0.028],
          [0, 0.600, 0.028],
          [0, 0.545, 0.024],
          [0, 0.488, 0.015],
        ],
        (t) => sampleStops([0.013, 0.016, 0.011, 0.011], t),
        18,
        14,
        true
      ),
      mat
    );
    g.add(tracheaMesh);
    meshes.push(tracheaMesh);

    // 左右主気管支
    for (const side of [1, -1]) {
      const bronchus = new THREE.Mesh(
        createTaperedTubeGeometry(
          [
            [0, 0.490, 0.015],
            [side * 0.032, 0.472, 0.014],
            [side * 0.062, 0.458, 0.012],
          ],
          (t) => THREE.MathUtils.lerp(0.0085, 0.0055, t),
          10,
          10,
          true
        ),
        mat
      );
      g.add(bronchus);
      meshes.push(bronchus);
    }

    // 気管軟骨輪ヒント
    for (let y = 0.505; y <= 0.585; y += 0.014) {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.012, 0.0018, 6, 16), mat);
      ring.position.set(0, y, 0.023);
      ring.rotation.x = Math.PI / 2;
      g.add(ring);
      meshes.push(ring);
    }

    organsGroup.add(g);
    registerOrgan('trachea', g, meshes, { baseEmissive: 0.14, baseOpacity: 0.68 });
  }

  // --------------------------------------------------------------------------
  // 6. 食道 (esophagus)
  // --------------------------------------------------------------------------
  {
    const anchor = ORGAN_ANCHORS.esophagus;
    const g = new THREE.Group();
    g.name = 'organ-esophagus';
    const mat = makeOrganMaterial(anchor.color, { opacity: 0.70, emissiveIntensity: 0.14 });
    const esoCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0, 0.635, 0.006),
      new THREE.Vector3(0, 0.530, -0.006),
      new THREE.Vector3(0.002, 0.430, -0.010),
      new THREE.Vector3(0.010, 0.340, 0.005),
      new THREE.Vector3(0.018, 0.300, 0.025), // 胃噴門部
    ]);
    const esoMesh = new THREE.Mesh(new THREE.TubeGeometry(esoCurve, 28, 0.0082, 12, false), mat);
    g.add(esoMesh);

    organsGroup.add(g);
    registerOrgan('esophagus', g, [esoMesh], { baseEmissive: 0.14, baseOpacity: 0.70 });
  }

  // --------------------------------------------------------------------------
  // 7. 胃 (stomach)
  // --------------------------------------------------------------------------
  {
    const anchor = ORGAN_ANCHORS.stomach;
    const g = new THREE.Group();
    g.name = 'organ-stomach';
    const mat = makeOrganMaterial(anchor.color, { opacity: 0.76, emissiveIntensity: 0.15 });

    const stomachMesh = new THREE.Mesh(
      createTaperedTubeGeometry(
        [
          [0.018, 0.300, 0.025], // 噴門
          [0.056, 0.296, 0.026], // 胃底部
          [0.068, 0.262, 0.038], // 胃体部大弯
          [0.042, 0.228, 0.042], // 幽門前庭部
          [0.004, 0.232, 0.032], // 幽門
        ],
        (t) => sampleStops([[0.013, 0.012], [0.026, 0.022], [0.032, 0.026], [0.022, 0.019], [0.011, 0.011]], t),
        26,
        16,
        true
      ),
      mat
    );
    g.add(stomachMesh);

    organsGroup.add(g);
    registerOrgan('stomach', g, [stomachMesh], { baseEmissive: 0.15, baseOpacity: 0.76 });
  }

  // --------------------------------------------------------------------------
  // 8. 脾 (spleen)
  // --------------------------------------------------------------------------
  {
    const anchor = ORGAN_ANCHORS.spleen;
    const g = new THREE.Group();
    g.name = 'organ-spleen';
    const mat = makeOrganMaterial(anchor.color, { opacity: 0.78, emissiveIntensity: 0.15 });

    const spleenMesh = new THREE.Mesh(
      createTaperedTubeGeometry(
        [
          [0.095, 0.285, -0.022],
          [0.108, 0.260, -0.010],
          [0.098, 0.234, 0.004],
        ],
        (t) => sampleStops([[0.012, 0.014], [0.020, 0.026], [0.012, 0.014]], t),
        14,
        12,
        true
      ),
      mat
    );
    g.add(spleenMesh);

    organsGroup.add(g);
    registerOrgan('spleen', g, [spleenMesh], { baseEmissive: 0.15, baseOpacity: 0.78 });
  }

  // --------------------------------------------------------------------------
  // 9. 肝 (liver) — 右左葉の楔形カスタム造形・鎌状/冠状/肝円索・臓側面圧痕・下大静脈溝・肝門三脈管
  // --------------------------------------------------------------------------
  {
    const anchor = ORGAN_ANCHORS.liver;
    const g = new THREE.Group();
    g.name = 'organ-liver';
    const meshes = [];

    // 肝実質（半透明エメラルド・内部の門脈分岐と「属する」中心接続を柔らかく透過表示）
    const parenchymaMat = makeOrganMaterial(anchor.color, {
      opacity: 0.60,
      emissiveIntensity: 0.13,
      roughness: 0.40,
      metalness: 0.05,
      depthWrite: false,
      side: THREE.FrontSide,
    });
    parenchymaMat.userData = { emissiveScale: 1.0, opacityScale: 1.0 };

    // 鎌状間膜・冠状間膜・肝円索（線維性結合組織の淡色アクセント）
    const ligCordMat = makeOrganMaterial(0xa7f3d0, {
      opacity: 0.78,
      emissiveIntensity: 0.09,
      roughness: 0.46,
      metalness: 0.02,
      depthWrite: true,
    });
    ligCordMat.userData = { emissiveScale: 0.46, opacityScale: 1.08 };

    const ligFinMat = makeOrganMaterial(0xd1fae5, {
      opacity: 0.34,
      emissiveIntensity: 0.06,
      roughness: 0.50,
      metalness: 0.0,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    ligFinMat.userData = { emissiveScale: 0.38, opacityScale: 0.58 };

    // 下大静脈（肝部・後面溝に収まる暗青系静脈）
    const ivcMat = makeOrganMaterial(0x60a5fa, {
      opacity: 0.74,
      emissiveIntensity: 0.09,
      roughness: 0.36,
      metalness: 0.06,
      depthWrite: true,
    });
    ivcMat.userData = { emissiveScale: 0.48, opacityScale: 1.05 };

    // 門脈本幹および肝内分岐（透過実質越しに見える青緑系の脈管樹）
    const portalMat = makeOrganMaterial(0x2dd4bf, {
      opacity: 0.72,
      emissiveIntensity: 0.11,
      roughness: 0.34,
      metalness: 0.06,
      depthWrite: true,
    });
    portalMat.userData = { emissiveScale: 0.62, opacityScale: 1.02 };

    const intraPortalMat = makeOrganMaterial(0x2dd4bf, {
      opacity: 0.42,
      emissiveIntensity: 0.10,
      roughness: 0.38,
      metalness: 0.04,
      depthWrite: false,
    });
    intraPortalMat.userData = { emissiveScale: 0.58, opacityScale: 0.70 };

    // 総肝管（肝門〜胆嚢頸部）と固有肝動脈ヒント
    const ductMat = makeOrganMaterial(0x86efac, {
      opacity: 0.80,
      emissiveIntensity: 0.12,
      roughness: 0.36,
      metalness: 0.04,
      depthWrite: true,
    });
    ductMat.userData = { emissiveScale: 0.72, opacityScale: 1.10 };

    const arteryMat = makeOrganMaterial(0xf47272, {
      opacity: 0.76,
      emissiveIntensity: 0.09,
      roughness: 0.36,
      metalness: 0.05,
      depthWrite: true,
    });
    arteryMat.userData = { emissiveScale: 0.44, opacityScale: 1.05 };

    const liverXMin = -0.110; // 右葉外側縁
    const liverXMax = 0.044;  // 左葉三角尖端

    // 右(-X)→左(+X)方向のパラメトリック肝実質表面（横隔面・鋭い肝下縁・胆嚢窩・腎圧痕・胃圧痕・尾状/方形葉・IVC溝）
    function evalLiverSurface(u, theta) {
      const uc = THREE.MathUtils.clamp(u, 0, 1);
      const x = THREE.MathUtils.lerp(liverXMin, liverXMax, uc);

      // 右外側縁は滑らかな楕円接線、左葉尖端は三角楔形に自然収束
      const rT = THREE.MathUtils.clamp(uc / 0.24, 0, 1);
      const rightCap = Math.sqrt(Math.max(0, 1 - (1 - rT) * (1 - rT)));
      const lT = THREE.MathUtils.clamp((1 - uc) / 0.24, 0, 1);
      const leftCap = Math.pow(Math.sin(lT * Math.PI * 0.5), 0.78);
      const endEnvelope = Math.max(0.001, rightCap * leftCap);

      // 横隔膜ドーム（PR#70想定 y≈0.356)・右肺底(y=0.356)・胸郭前面(z=0.076)・胃/食道/大動脈・結腸曲との干渉を回避
      const yTopBase = sampleSmoothStops([0.300, 0.324, 0.334, 0.333, 0.327, 0.322, 0.317, 0.307], uc);
      const yBotBase = sampleSmoothStops([0.240, 0.224, 0.233, 0.247, 0.260, 0.274, 0.285, 0.296], uc);
      const zFrontBase = sampleSmoothStops([0.036, 0.056, 0.065, 0.067, 0.064, 0.061, 0.059, 0.052], uc);
      const zBackBase = sampleSmoothStops([-0.010, -0.021, -0.025, -0.025, -0.014, 0.032, 0.041, 0.044], uc);

      const yMid = (yTopBase + yBotBase) * 0.5;
      const ry = Math.max(0.0018, (yTopBase - yBotBase) * 0.5) * endEnvelope;
      const zMid = (zFrontBase + zBackBase) * 0.5;
      const rz = Math.max(0.0018, (zFrontBase - zBackBase) * 0.5) * endEnvelope;

      const sinT = Math.sin(theta); // +1: 横隔面(上) / -1: 臓側面(下)
      const cosT = Math.cos(theta); // +1: 前面(+Z) / -1: 後面(-Z)

      let dy = ry * sinT;
      let dz = rz * cosT;

      // 肝下縁（前下角）の鋭い楔形ベベル
      const antEdgeBoost = Math.pow(Math.max(0, cosT) * Math.max(0, -sinT), 0.9);
      dz += rz * 0.18 * antEdgeBoost;
      dy -= ry * 0.16 * antEdgeBoost;

      // 右葉後上面（無漿膜野付近）の鈍い丸みと、後下面の斜め臓側傾斜
      const rightWeight = 1 - THREE.MathUtils.smoothstep(uc, 0.08, 0.66);
      const postSupFactor = Math.max(0, -cosT) * Math.max(0, sinT);
      dy += ry * 0.10 * postSupFactor * rightWeight;
      dz -= rz * 0.07 * postSupFactor * rightWeight;

      const postInfFactor = Math.max(0, -cosT) * Math.max(0, -sinT);
      dy += ry * 0.30 * postInfFactor * rightWeight;
      dz += rz * 0.12 * postInfFactor * rightWeight;

      // 前胸壁（肋骨弓）に沿うわずかな前方弯隆
      dz += 0.0042 * Math.sin(uc * Math.PI) * Math.max(0, cosT) * endEnvelope;

      let py = yMid + dy;
      let pz = zMid + dz;

      // 1. 鎌状間膜裂・肝円索切痕（左右葉の境界）
      const falcXCenter = THREE.MathUtils.lerp(-0.011, -0.018, Math.max(0, sinT));
      const falcBell = Math.exp(-Math.pow((x - falcXCenter) / 0.010, 2));
      pz -= 0.0044 * falcBell * THREE.MathUtils.smoothstep(cosT, -0.15, 0.55) * endEnvelope;
      py += 0.0075 * falcBell * (1 - THREE.MathUtils.smoothstep(sinT, -0.75, 0.30)) * (0.35 + 0.65 * Math.max(0, cosT)) * endEnvelope;

      // 2. 胆嚢窩（既存胆嚢を干渉なく包み込む下面の凹み）
      const infMask = 1 - THREE.MathUtils.smoothstep(sinT, -0.62, 0.08);
      const gbX = (x - (-0.064)) / 0.024;
      const gbZ = (pz - 0.045) / 0.022;
      const gbBell = Math.exp(-(gbX * gbX + gbZ * gbZ));
      py += 0.0185 * gbBell * infMask * endEnvelope;

      // 3. 腎圧痕（右腎上極とのクリアランスを確保する後下面の凹み）
      const renX = (x - (-0.056)) / 0.027;
      const renZ = (pz - (-0.024)) / 0.024;
      const renBell = Math.exp(-(renX * renX + renZ * renZ));
      const postInfMask = (1 - THREE.MathUtils.smoothstep(sinT, -0.55, 0.15)) * (1 - THREE.MathUtils.smoothstep(cosT, -0.55, 0.25));
      py += 0.0110 * renBell * postInfMask * endEnvelope;
      pz += 0.0052 * renBell * postInfMask * endEnvelope;

      // 4. 下大静脈溝（後面縦溝）
      const ivcBell = Math.exp(-Math.pow((x - (-0.029)) / 0.0095, 2));
      const postMask = 1 - THREE.MathUtils.smoothstep(cosT, -0.80, -0.15);
      pz += 0.0072 * ivcBell * postMask * endEnvelope;

      // 5. 尾状葉の穏やかな後方膨隆
      const caudBell = Math.exp(-(Math.pow((x - (-0.015)) / 0.009, 2) + Math.pow((py - 0.286) / 0.024, 2)));
      pz -= 0.0058 * caudBell * postMask * endEnvelope;

      // 6. 方形葉の穏やかな膨隆（肝円索裂と胆嚢窩の間）
      const quadBell = Math.exp(-(Math.pow((x - (-0.036)) / 0.013, 2) + Math.pow((pz - 0.038) / 0.018, 2)));
      py -= 0.0038 * quadBell * infMask * endEnvelope;

      // 7. 胃圧痕（左葉後下面の凹み）
      const gasBell = Math.exp(-Math.pow((x - 0.018) / 0.024, 2));
      pz += 0.0042 * gasBell * (1 - THREE.MathUtils.smoothstep(cosT, -0.75, 0.15)) * endEnvelope;

      // 8. 正中上面の心圧痕と右葉横隔面のなだらかな丸み
      py -= 0.0028 * Math.exp(-Math.pow((x - 0.004) / 0.028, 2)) * Math.max(0, sinT) * endEnvelope;
      py += 0.0026 * Math.exp(-Math.pow((x - (-0.062)) / 0.052, 2)) * Math.max(0, sinT) * endEnvelope;

      return new THREE.Vector3(x, py, pz);
    }

    // 9a. 肝実質カスタム BufferGeometry（外向き法線・シーム法線平均・両端極整列）
    const uSegs = 44;
    const rSegs = 30;
    const cols = rSegs + 1;
    const positions = [];
    const uvs = [];
    const indices = [];

    for (let i = 0; i <= uSegs; i++) {
      const u = i / uSegs;
      for (let j = 0; j <= rSegs; j++) {
        const s = j / rSegs;
        const p = evalLiverSurface(u, s * Math.PI * 2);
        positions.push(p.x, p.y, p.z);
        uvs.push(u, s);
      }
    }

    // (dP/du) × (dP/dtheta) = (+X) × (+Y) = +Z（外向き）となる巻き順
    for (let i = 0; i < uSegs; i++) {
      for (let j = 0; j < rSegs; j++) {
        const a = i * cols + j;
        const b = (i + 1) * cols + j;
        const c = (i + 1) * cols + (j + 1);
        const d = i * cols + (j + 1);
        indices.push(a, b, d);
        indices.push(b, c, d);
      }
    }

    // 右外側・左尖端極キャップ閉鎖
    const addLiverCap = (ringOffset, uCoord, flip) => {
      let cx = 0;
      let cy = 0;
      let cz = 0;
      for (let j = 0; j < rSegs; j++) {
        const base = (ringOffset + j) * 3;
        cx += positions[base];
        cy += positions[base + 1];
        cz += positions[base + 2];
      }
      const capIdx = positions.length / 3;
      positions.push(cx / rSegs, cy / rSegs, cz / rSegs);
      uvs.push(uCoord, 0.5);
      for (let j = 0; j < rSegs; j++) {
        const a = ringOffset + j;
        const b = ringOffset + j + 1;
        if (flip) indices.push(capIdx, b, a);
        else indices.push(capIdx, a, b);
      }
      return capIdx;
    };
    const rightCapIdx = addLiverCap(0, 0, false);
    const leftCapIdx = addLiverCap(uSegs * cols, 1, true);

    const liverGeo = new THREE.BufferGeometry();
    liverGeo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    liverGeo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    liverGeo.setIndex(indices);
    liverGeo.computeVertexNormals();

    // シーム (j=0 / j=rSegs) 法線を平均化して継ぎ目を完全に消去し、極法線を外向きへ整列
    const normalAttr = liverGeo.attributes.normal;
    const nA = new THREE.Vector3();
    const nB = new THREE.Vector3();
    for (let i = 0; i <= uSegs; i++) {
      const idx0 = i * cols;
      const idx1 = idx0 + rSegs;
      nA.fromBufferAttribute(normalAttr, idx0);
      nB.fromBufferAttribute(normalAttr, idx1);
      nA.add(nB).normalize();
      normalAttr.setXYZ(idx0, nA.x, nA.y, nA.z);
      normalAttr.setXYZ(idx1, nA.x, nA.y, nA.z);
    }
    normalAttr.setXYZ(rightCapIdx, -1, 0, 0);
    normalAttr.setXYZ(leftCapIdx, 1, 0, 0);
    normalAttr.needsUpdate = true;

    const liverMesh = new THREE.Mesh(liverGeo, parenchymaMat);
    liverMesh.name = 'liver-parenchyma';
    liverMesh.renderOrder = 2;
    g.add(liverMesh);
    meshes.push(liverMesh);

    // 9b. 鎌状間膜（基部コード＋半透明ひれ膜）
    const falcSteps = 22;
    const falcPts = [];
    const finPos = [];
    const finUvs = [];
    const finIdx = [];

    for (let i = 0; i <= falcSteps; i++) {
      const s = i / falcSteps;
      const th = THREE.MathUtils.lerp(-0.36 * Math.PI, 0.56 * Math.PI, s);
      const fx = THREE.MathUtils.lerp(-0.011, -0.018, Math.max(0, Math.sin(th)));
      const uF = (fx - liverXMin) / (liverXMax - liverXMin);
      const p = evalLiverSurface(uF, th);
      const nLen = Math.hypot(Math.sin(th), Math.cos(th)) || 1;
      const sy = Math.sin(th) / nLen;
      const cz = Math.cos(th) / nLen;
      falcPts.push([p.x, p.y + sy * 0.0012, p.z + cz * 0.0015]);

      const finOut = 0.0018 + 0.0056 * Math.sin(s * Math.PI) * (1 - 0.3 * s);
      finPos.push(p.x, p.y - 0.0005, p.z - 0.0006);
      finPos.push(
        p.x + 0.0016 * Math.sin(s * Math.PI),
        p.y + Math.sin(th) * finOut * 0.45,
        p.z + Math.cos(th) * finOut
      );
      finUvs.push(0, s, 1, s);
      if (i < falcSteps) {
        const a = i * 2;
        finIdx.push(a, a + 2, a + 1, a + 1, a + 2, a + 3);
      }
    }

    const falcCordMesh = new THREE.Mesh(
      createTaperedTubeGeometry(falcPts, (t) => 0.0012 + 0.0019 * Math.sin(t * Math.PI), 22, 8, true),
      ligCordMat
    );
    falcCordMesh.name = 'liver-falciform-cord';
    falcCordMesh.renderOrder = 3;
    g.add(falcCordMesh);
    meshes.push(falcCordMesh);

    const falcFinGeo = new THREE.BufferGeometry();
    falcFinGeo.setAttribute('position', new THREE.Float32BufferAttribute(finPos, 3));
    falcFinGeo.setAttribute('uv', new THREE.Float32BufferAttribute(finUvs, 2));
    falcFinGeo.setIndex(finIdx);
    falcFinGeo.computeVertexNormals();
    const falcFinMesh = new THREE.Mesh(falcFinGeo, ligFinMat);
    falcFinMesh.name = 'liver-falciform-fin';
    falcFinMesh.renderOrder = 3;
    g.add(falcFinMesh);
    meshes.push(falcFinMesh);

    // 9c. 冠状間膜前葉ヒント（左右へ広がる上縁リッジ）
    const corRightPts = [];
    const corLeftPts = [];
    for (let i = 0; i <= 10; i++) {
      const s = i / 10;
      const xR = THREE.MathUtils.lerp(-0.018, -0.072, s);
      const pR = evalLiverSurface((xR - liverXMin) / (liverXMax - liverXMin), THREE.MathUtils.lerp(0.56, 0.64, s) * Math.PI);
      corRightPts.push([pR.x, pR.y + 0.0009, pR.z - 0.0004]);

      const xL = THREE.MathUtils.lerp(-0.018, 0.020, s);
      const pL = evalLiverSurface((xL - liverXMin) / (liverXMax - liverXMin), THREE.MathUtils.lerp(0.56, 0.62, s) * Math.PI);
      corLeftPts.push([pL.x, pL.y + 0.0009, pL.z - 0.0004]);
    }
    for (const [name, pts] of [['liver-coronary-R', corRightPts], ['liver-coronary-L', corLeftPts]]) {
      const corMesh = new THREE.Mesh(
        createTaperedTubeGeometry(pts, (t) => THREE.MathUtils.lerp(0.0016, 0.0007, t), 12, 6, true),
        ligCordMat
      );
      corMesh.name = name;
      corMesh.renderOrder = 3;
      g.add(corMesh);
      meshes.push(corMesh);
    }

    // 9d. 肝円索（臍切痕から前下方の臍方向へ細く伸びる索状構造）
    const pNotch = evalLiverSurface((-0.011 - liverXMin) / (liverXMax - liverXMin), -0.30 * Math.PI);
    const roundLigMesh = new THREE.Mesh(
      createTaperedTubeGeometry(
        [
          [pNotch.x, pNotch.y + 0.0015, pNotch.z - 0.003],
          [pNotch.x + 0.002, pNotch.y - 0.005, pNotch.z + 0.003],
          [-0.005, 0.236, 0.068],
          [-0.001, 0.220, 0.072],
        ],
        (t) => THREE.MathUtils.lerp(0.0021, 0.0009, t),
        14,
        8,
        true
      ),
      ligCordMat
    );
    roundLigMesh.name = 'liver-round-ligament';
    roundLigMesh.renderOrder = 3;
    g.add(roundLigMesh);
    meshes.push(roundLigMesh);

    // 9e. 下大静脈・肝部（後面のIVC溝に沿って走行）
    const ivcMesh = new THREE.Mesh(
      createTaperedTubeGeometry(
        [
          [-0.029, 0.240, -0.018],
          [-0.029, 0.268, -0.020],
          [-0.028, 0.302, -0.018],
          [-0.024, 0.330, -0.014],
        ],
        (t) => sampleStops([0.0038, 0.0066, 0.0070, 0.0045], t),
        16,
        12,
        true
      ),
      ivcMat
    );
    ivcMesh.name = 'liver-ivc-retrohepatic';
    ivcMesh.renderOrder = 2;
    g.add(ivcMesh);
    meshes.push(ivcMesh);

    // 9f. 肝門三脈管（門脈本幹＋肝内分岐・総肝管→胆嚢頸・固有肝動脈）
    const portalMainMesh = new THREE.Mesh(
      createTaperedTubeGeometry(
        [
          [-0.024, 0.232, 0.000],
          [-0.027, 0.246, 0.008],
          [-0.032, 0.260, 0.016],
        ],
        (t) => sampleStops([0.0028, 0.0052, 0.0046], t),
        12,
        10,
        true
      ),
      portalMat
    );
    portalMainMesh.name = 'liver-portal-main';
    portalMainMesh.renderOrder = 2;
    g.add(portalMainMesh);
    meshes.push(portalMainMesh);

    const intraBranches = [
      {
        name: 'liver-portal-R1',
        pts: [[-0.032, 0.260, 0.016], [-0.056, 0.278, 0.022], [-0.084, 0.288, 0.018]],
        r: [0.0038, 0.0014],
        ts: 14,
      },
      {
        name: 'liver-portal-R2',
        pts: [[-0.056, 0.278, 0.022], [-0.068, 0.304, 0.028], [-0.076, 0.316, 0.022]],
        r: [0.0025, 0.0009],
        ts: 10,
      },
      {
        name: 'liver-portal-R3',
        pts: [[-0.056, 0.278, 0.022], [-0.076, 0.256, 0.026], [-0.088, 0.246, 0.022]],
        r: [0.0022, 0.0009],
        ts: 10,
      },
      {
        name: 'liver-portal-L',
        pts: [[-0.032, 0.260, 0.016], [-0.012, 0.282, 0.036], [0.018, 0.299, 0.048]],
        r: [0.0032, 0.0011],
        ts: 14,
      },
    ];
    for (const br of intraBranches) {
      const brMesh = new THREE.Mesh(
        createTaperedTubeGeometry(br.pts, (t) => THREE.MathUtils.lerp(br.r[0], br.r[1], t), br.ts, 7, true),
        intraPortalMat
      );
      brMesh.name = br.name;
      brMesh.renderOrder = 1;
      g.add(brMesh);
      meshes.push(brMesh);
    }

    const hepaticDuctMesh = new THREE.Mesh(
      createTaperedTubeGeometry(
        [
          [-0.036, 0.257, 0.019],
          [-0.044, 0.248, 0.029],
          [-0.052, 0.242, 0.036], // 既存胆嚢の頸部へ連続
        ],
        (t) => THREE.MathUtils.lerp(0.0020, 0.0015, t),
        10,
        8,
        true
      ),
      ductMat
    );
    hepaticDuctMesh.name = 'liver-hepatic-duct';
    hepaticDuctMesh.renderOrder = 3;
    g.add(hepaticDuctMesh);
    meshes.push(hepaticDuctMesh);

    const hepaticArteryMesh = new THREE.Mesh(
      createTaperedTubeGeometry(
        [
          [-0.018, 0.236, 0.008],
          [-0.024, 0.248, 0.015],
          [-0.030, 0.262, 0.020],
        ],
        (t) => sampleStops([0.0009, 0.0017, 0.0012], t),
        10,
        8,
        true
      ),
      arteryMat
    );
    hepaticArteryMesh.name = 'liver-hepatic-artery';
    hepaticArteryMesh.renderOrder = 3;
    g.add(hepaticArteryMesh);
    meshes.push(hepaticArteryMesh);

    organsGroup.add(g);
    registerOrgan('liver', g, meshes, {
      baseEmissive: 0.13,
      baseOpacity: 0.60,
      maxOpacity: 0.88,
      passEmissive: 0.24,
      luoEmissive: 0.42,
      belongEmissive: 1.05,
    });
  }

  // --------------------------------------------------------------------------
  // 10. 胆 (gallbladder)
  // --------------------------------------------------------------------------
  {
    const anchor = ORGAN_ANCHORS.gallbladder;
    const g = new THREE.Group();
    g.name = 'organ-gallbladder';
    const mat = makeOrganMaterial(anchor.color, { opacity: 0.84, emissiveIntensity: 0.16 });

    const gbBody = new THREE.Mesh(
      createTaperedTubeGeometry(
        [
          [-0.052, 0.242, 0.036],
          [-0.065, 0.220, 0.046],
          [-0.072, 0.205, 0.052],
        ],
        (t) => sampleStops([0.005, 0.014, 0.011], t),
        14,
        12,
        true
      ),
      mat
    );
    g.add(gbBody);

    organsGroup.add(g);
    registerOrgan('gallbladder', g, [gbBody], { baseEmissive: 0.16, baseOpacity: 0.84 });
  }

  // --------------------------------------------------------------------------
  // 11. 大腸 (large_intestine)
  // --------------------------------------------------------------------------
  {
    const anchor = ORGAN_ANCHORS.large_intestine;
    const g = new THREE.Group();
    g.name = 'organ-large_intestine';
    const mat = makeOrganMaterial(anchor.color, { opacity: 0.62, emissiveIntensity: 0.12 });

    const colonPts = [
      [-0.074, 0.042, 0.034], // 盲腸
      [-0.080, 0.110, 0.030], // 上行結腸
      [-0.076, 0.172, 0.038], // 右結腸曲
      [-0.030, 0.168, 0.056], // 横行結腸右
      [0.030, 0.168, 0.056],  // 横行結腸左
      [0.082, 0.182, 0.032],  // 左結腸曲
      [0.084, 0.105, 0.025],  // 下行結腸
      [0.062, 0.035, 0.022],  // S状結腸
      [0.008, 0.010, -0.012],
      [0.000, -0.045, -0.026], // 直腸
    ];
    // 膨起（ハウストラ）を周期変調で表現
    const colonMesh = new THREE.Mesh(
      createTaperedTubeGeometry(
        colonPts,
        (t) => 0.0185 + 0.0028 * Math.sin(t * Math.PI * 26),
        68,
        14,
        true
      ),
      mat
    );
    g.add(colonMesh);

    organsGroup.add(g);
    registerOrgan('large_intestine', g, [colonMesh], { baseEmissive: 0.12, baseOpacity: 0.62 });
  }

  // --------------------------------------------------------------------------
  // 12. 小腸 (small_intestine)
  // --------------------------------------------------------------------------
  {
    const anchor = ORGAN_ANCHORS.small_intestine;
    const g = new THREE.Group();
    g.name = 'organ-small_intestine';
    const mat = makeOrganMaterial(anchor.color, { opacity: 0.72, emissiveIntensity: 0.14 });

    const siCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-0.020, 0.165, 0.032),
      new THREE.Vector3(0.042, 0.148, 0.045),
      new THREE.Vector3(-0.044, 0.132, 0.048),
      new THREE.Vector3(0.048, 0.114, 0.044),
      new THREE.Vector3(-0.046, 0.096, 0.050),
      new THREE.Vector3(0.042, 0.078, 0.046),
      new THREE.Vector3(-0.038, 0.060, 0.042),
      new THREE.Vector3(0.024, 0.046, 0.036),
      new THREE.Vector3(-0.055, 0.048, 0.034),
    ]);
    const siMesh = new THREE.Mesh(new THREE.TubeGeometry(siCurve, 84, 0.0115, 10, false), mat);
    g.add(siMesh);

    organsGroup.add(g);
    registerOrgan('small_intestine', g, [siMesh], { baseEmissive: 0.14, baseOpacity: 0.72 });
  }

  // --------------------------------------------------------------------------
  // 13. 腎 (kidneys)
  // --------------------------------------------------------------------------
  {
    const anchor = ORGAN_ANCHORS.kidneys;
    const g = new THREE.Group();
    g.name = 'organ-kidneys';
    const mat = makeOrganMaterial(anchor.color, { opacity: 0.80, emissiveIntensity: 0.16 });
    const ureterMat = makeOrganMaterial(0x7dd3fc, { opacity: 0.50, emissiveIntensity: 0.12 });
    const meshes = [];

    for (const side of [1, -1]) {
      // 右腎(-X)は肝臓があるためわずかに低い
      const yOffset = side < 0 ? -0.008 : 0.005;
      const kMesh = new THREE.Mesh(
        createTaperedTubeGeometry(
          [
            [side * 0.048, 0.226 + yOffset, -0.044],
            [side * 0.064, 0.200 + yOffset, -0.048],
            [side * 0.048, 0.174 + yOffset, -0.042],
          ],
          (t) => sampleStops([[0.013, 0.012], [0.021, 0.017], [0.013, 0.012]], t),
          14,
          12,
          true
        ),
        mat
      );
      g.add(kMesh);
      meshes.push(kMesh);

      // 尿管 → 膀胱へ
      const ureterCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(side * 0.045, 0.195 + yOffset, -0.036),
        new THREE.Vector3(side * 0.038, 0.095, -0.018),
        new THREE.Vector3(side * 0.020, -0.025, 0.034),
      ]);
      const ureterMesh = new THREE.Mesh(new THREE.TubeGeometry(ureterCurve, 20, 0.0032, 8, false), ureterMat);
      g.add(ureterMesh);
      meshes.push(ureterMesh);
    }

    organsGroup.add(g);
    registerOrgan('kidneys', g, meshes, { baseEmissive: 0.16, baseOpacity: 0.78 });
  }

  // --------------------------------------------------------------------------
  // 14. 膀胱 (bladder)
  // --------------------------------------------------------------------------
  {
    const anchor = ORGAN_ANCHORS.bladder;
    const g = new THREE.Group();
    g.name = 'organ-bladder';
    const mat = makeOrganMaterial(anchor.color, { opacity: 0.76, emissiveIntensity: 0.16 });

    const bladderMesh = new THREE.Mesh(new THREE.SphereGeometry(anchor.radius, 22, 16), mat);
    bladderMesh.position.set(anchor.center[0], anchor.center[1], anchor.center[2]);
    bladderMesh.scale.set(1.02, 0.88, 0.86);
    g.add(bladderMesh);

    organsGroup.add(g);
    registerOrgan('bladder', g, [bladderMesh], { baseEmissive: 0.16, baseOpacity: 0.76 });
  }

  // --------------------------------------------------------------------------
  // 15. 脳 (brain)
  // --------------------------------------------------------------------------
  {
    const anchor = ORGAN_ANCHORS.brain;
    const g = new THREE.Group();
    g.name = 'organ-brain';
    const mat = makeOrganMaterial(anchor.color, { opacity: 0.68, emissiveIntensity: 0.16 });
    const meshes = [];

    for (const side of [1, -1]) {
      const hemiGeo = new THREE.SphereGeometry(0.044, 22, 16);
      const pos = hemiGeo.attributes.position;
      for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i);
        const y = pos.getY(i);
        const z = pos.getZ(i);
        const fold = 1 + 0.045 * Math.sin(x * 160) * Math.cos(z * 140);
        pos.setXYZ(i, x * 0.76 * fold, y * 0.92 * fold, z * 1.28 * fold);
      }
      hemiGeo.computeVertexNormals();
      const hemiMesh = new THREE.Mesh(hemiGeo, mat);
      hemiMesh.position.set(side * 0.025, 0.818, -0.002);
      g.add(hemiMesh);
      meshes.push(hemiMesh);

      // 小脳
      const cereb = new THREE.Mesh(new THREE.SphereGeometry(0.021, 14, 12), mat);
      cereb.scale.set(1.0, 0.78, 0.95);
      cereb.position.set(side * 0.020, 0.765, -0.036);
      g.add(cereb);
      meshes.push(cereb);
    }

    // 脳幹
    const stem = new THREE.Mesh(
      createTaperedTubeGeometry(
        [[0, 0.782, -0.008], [0, 0.742, -0.014], [0, 0.695, -0.016]],
        (t) => THREE.MathUtils.lerp(0.012, 0.008, t),
        10,
        10,
        true
      ),
      mat
    );
    g.add(stem);
    meshes.push(stem);

    organsGroup.add(g);
    registerOrgan('brain', g, meshes, { baseEmissive: 0.16, baseOpacity: 0.68 });
  }

  // --------------------------------------------------------------------------
  // 16. 目系：眼球背面〜視神経 (eye_system)
  // --------------------------------------------------------------------------
  {
    const anchor = ORGAN_ANCHORS.eye_system;
    const g = new THREE.Group();
    g.name = 'organ-eye_system';
    const eyeMat = makeOrganMaterial(anchor.color, { opacity: 0.78, emissiveIntensity: 0.18 });
    const nerveMat = makeOrganMaterial(0x22d3ee, { opacity: 0.82, emissiveIntensity: 0.22 });
    const meshes = [];

    for (const side of [1, -1]) {
      const ex = side * 0.032;
      const ey = 0.775;
      const ez = 0.058;

      const eyeball = new THREE.Mesh(new THREE.SphereGeometry(0.0135, 16, 14), eyeMat);
      eyeball.position.set(ex, ey, ez);
      g.add(eyeball);
      meshes.push(eyeball);

      // 眼球背面〜視神経交叉〜視索（目系）
      const nerveCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(ex, ey, ez - 0.012),
        new THREE.Vector3(ex * 0.55, ey - 0.002, 0.025),
        new THREE.Vector3(0, ey - 0.003, 0.012), // 視交叉
        new THREE.Vector3(-side * 0.016, ey - 0.002, -0.006),
      ]);
      const nerveMesh = new THREE.Mesh(new THREE.TubeGeometry(nerveCurve, 18, 0.0034, 8, false), nerveMat);
      g.add(nerveMesh);
      meshes.push(nerveMesh);
    }

    organsGroup.add(g);
    registerOrgan('eye_system', g, meshes, { baseEmissive: 0.20, baseOpacity: 0.80 });
  }

  // --------------------------------------------------------------------------
  // 17. 三焦エリア枠：上焦（胸腔）・中焦（横隔膜〜臍）・下焦（臍〜骨盤腔）
  // --------------------------------------------------------------------------
  const sanjiaoDefs = [
    { key: 'sanjiao_upper', label: '上焦' },
    { key: 'sanjiao_middle', label: '中焦' },
    { key: 'sanjiao_lower', label: '下焦' },
  ];

  for (const def of sanjiaoDefs) {
    const anchor = ORGAN_ANCHORS[def.key];
    const [bx, by, bz] = anchor.bounds;
    const rx = bx * 0.5;
    const ry = by * 0.5;
    const rz = bz * 0.5;

    const g = new THREE.Group();
    g.name = `zone-${def.key}`;
    g.position.set(anchor.center[0], anchor.center[1], anchor.center[2]);

    const shellMat = makeOrganMaterial(anchor.color, {
      opacity: 0.06,
      emissiveIntensity: 0.12,
      roughness: 0.25,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const ringMat = makeOrganMaterial(anchor.color, {
      opacity: 0.45,
      emissiveIntensity: 0.28,
      depthWrite: false,
    });

    // 半透明の立体楕円筒シェル（上下オープン）
    const cylGeo = new THREE.CylinderGeometry(1, 1, by * 0.86, 36, 1, true);
    cylGeo.scale(rx, 1, rz);
    const cylMesh = new THREE.Mesh(cylGeo, shellMat);
    g.add(cylMesh);

    // 上端・下端の境界リング
    const meshes = [cylMesh];
    for (const yOff of [ry * 0.86, -ry * 0.86]) {
      const pts = [];
      const segs = 40;
      for (let i = 0; i < segs; i++) {
        const th = (i / segs) * Math.PI * 2;
        pts.push(new THREE.Vector3(Math.cos(th) * rx, yOff, Math.sin(th) * rz));
      }
      const loopCurve = new THREE.CatmullRomCurve3(pts, true);
      const ringMesh = new THREE.Mesh(new THREE.TubeGeometry(loopCurve, 48, 0.0028, 6, true), ringMat);
      g.add(ringMesh);
      meshes.push(ringMesh);
    }

    // 4本の縦フレームリブ（側方・前後斜め）
    for (const angleDeg of [35, 145, 215, 325]) {
      const th = THREE.MathUtils.degToRad(angleDeg);
      const px = Math.cos(th) * rx;
      const pz = Math.sin(th) * rz;
      const ribCurve = new THREE.LineCurve3(
        new THREE.Vector3(px, -ry * 0.86, pz),
        new THREE.Vector3(px, ry * 0.86, pz)
      );
      const ribMesh = new THREE.Mesh(new THREE.TubeGeometry(ribCurve, 4, 0.0020, 6, false), ringMat);
      g.add(ribMesh);
      meshes.push(ribMesh);
    }

    sanjiaoGroup.add(g);
    registerOrgan(def.key, g, meshes, {
      baseEmissive: 0.18,
      baseOpacity: 0.25,
      luoEmissive: 0.85,
      belongEmissive: 2.1,
    });
  }

  return { organsGroup, sanjiaoGroup, registry };
}

// ============================================================================
// シーン・カメラ・ポストプロセス（EffectComposer + UnrealBloomPass）統括クラス
// ============================================================================

export class AnatomyScene {
  /**
   * @param {HTMLElement} container
   * @param {object} [options]
   */
  constructor(container, options = {}) {
    if (!container) {
      throw new Error('AnatomyScene: container element is required.');
    }
    this.container = container;
    this.options = options;
    this.disposed = false;
    this.rafId = null;
    this.clock = new THREE.Clock();
    this.updateCallbacks = new Set();

    // 透過状態・カメラ補間ステート
    this.silhouetteTargetMode = 'surface'; // 'surface' | 'internal'
    this.silhouetteTargetFactor = 1.0;
    this.silhouetteAlphaFactor = 1.0; // 1.0 = surface, 0.0 = internal
    this.cameraAnim = null;

    const width = Math.max(container.clientWidth || window.innerWidth, 1);
    const height = Math.max(container.clientHeight || window.innerHeight, 1);

    // 1. Scene
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x060a10);
    this.scene.fog = new THREE.FogExp2(0x060a10, 0.11);

    // 2. Camera（初期視点は全身正面）
    const initPreset = CAMERA_PRESETS[0];
    this.camera = new THREE.PerspectiveCamera(42, width / height, 0.05, 30);
    this.camera.position.set(...initPreset.position);

    // 3. Renderer
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    container.appendChild(this.renderer.domElement);

    // 4. OrbitControls
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.065;
    this.controls.minDistance = 0.35;
    this.controls.maxDistance = 4.6;
    this.controls.maxPolarAngle = Math.PI * 0.92;
    this.controls.minPolarAngle = Math.PI * 0.08;
    this.controls.target.set(...initPreset.target);
    this.controls.update();

    // ユーザー操作開始時は自動カメラ補間をキャンセル
    this.controls.addEventListener('start', () => {
      this.cameraAnim = null;
    });

    // 5. Post-processing: EffectComposer + RenderPass + UnrealBloomPass + OutputPass
    const maxSamples = this.renderer.capabilities.maxSamples ?? 0;
    const renderTarget = new THREE.WebGLRenderTarget(width, height, {
      type: THREE.HalfFloatType,
      samples: Math.min(4, maxSamples),
    });
    this.composer = new EffectComposer(this.renderer, renderTarget);
    this.renderPass = new RenderPass(this.scene, this.camera);
    this.composer.addPass(this.renderPass);

    this.bloomPass = new UnrealBloomPass(
      new THREE.Vector2(width, height),
      options.bloomStrength ?? 0.48,
      options.bloomRadius ?? 0.38,
      options.bloomThreshold ?? 0.84
    );
    this.composer.addPass(this.bloomPass);

    this.outputPass = new OutputPass();
    this.composer.addPass(this.outputPass);

    // 6. ライティング
    this._setupLights();

    // 7. 基準床グリッド（足底 y = -0.88）
    this._setupFloorReference();

    // 8. 人体シルエット（ガラス／レントゲン調）
    this.xrayMaterial = createSilhouetteShaderMaterial();
    const { group: silhouetteGroup, spineMat } = buildHumanSilhouette(this.xrayMaterial);
    this.silhouetteGroup = silhouetteGroup;
    this.spineMaterial = spineMat;
    this.scene.add(this.silhouetteGroup);

    // 9. 臓腑・三焦モデル
    const { organsGroup, sanjiaoGroup, registry } = buildOrgansAndZones();
    this.organsGroup = organsGroup;
    this.sanjiaoGroup = sanjiaoGroup;
    this.organRegistry = registry;
    this.scene.add(this.organsGroup);
    this.scene.add(this.sanjiaoGroup);

    // 10. Task 3 (flow_engine.js) 用の経脈・ラベルグループ
    this.meridianLayerGroup = new THREE.Group();
    this.meridianLayerGroup.name = 'meridian-flow-layer';
    this.scene.add(this.meridianLayerGroup);

    this.labelLayerGroup = new THREE.Group();
    this.labelLayerGroup.name = 'meridian-label-layer';
    this.scene.add(this.labelLayerGroup);

    // 11. リサイズ監視
    this._handleResize = this.resize.bind(this);
    if (typeof ResizeObserver !== 'undefined') {
      this._resizeObserver = new ResizeObserver(this._handleResize);
      this._resizeObserver.observe(this.container);
    } else {
      window.addEventListener('resize', this._handleResize);
    }

    // 12. 描画ループ開始
    if (options.autoStart !== false) {
      this.start();
    }
  }

  _setupLights() {
    const hemi = new THREE.HemisphereLight(0x93c5fd, 0x0b1526, 0.72);
    this.scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xe0f2fe, 1.35);
    keyLight.position.set(1.6, 2.2, 2.4);
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.85);
    rimLight.position.set(-1.8, 1.1, -2.0);
    this.scene.add(rimLight);

    const fillLight = new THREE.PointLight(0x2dd4bf, 0.55, 5.5);
    fillLight.position.set(0, -0.35, 1.4);
    this.scene.add(fillLight);
  }

  _setupFloorReference() {
    this.floorGroup = new THREE.Group();
    this.floorGroup.name = 'floor-reference';
    this.floorGroup.position.y = BODY_PROPORTIONS.soleY;

    const polarGrid = new THREE.PolarGridHelper(0.75, 12, 5, 48, 0x1e3a5f, 0x0f243d);
    if (polarGrid.material) {
      polarGrid.material.transparent = true;
      polarGrid.material.opacity = 0.42;
      polarGrid.material.depthWrite = false;
    }
    this.floorGroup.add(polarGrid);

    // 解剖学的正位の前後(+Z/-Z)方向リング
    const ringGeo = new THREE.RingGeometry(0.46, 0.468, 64);
    ringGeo.rotateX(-Math.PI / 2);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.25,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.floorGroup.add(new THREE.Mesh(ringGeo, ringMat));
    this.scene.add(this.floorGroup);
  }

  /**
   * 体内／体表に応じて人体シルエットの透過状態を切り替え
   * @param {'internal'|'surface'|boolean|number} modeOrFactor
   */
  setSilhouetteTransparency(modeOrFactor) {
    if (typeof modeOrFactor === 'number') {
      this.silhouetteTargetMode = modeOrFactor < 0.5 ? 'internal' : 'surface';
      this.silhouetteTargetFactor = THREE.MathUtils.clamp(modeOrFactor, 0, 1);
    } else if (modeOrFactor === 'internal' || modeOrFactor === true) {
      this.silhouetteTargetMode = 'internal';
      this.silhouetteTargetFactor = 0.0;
    } else {
      this.silhouetteTargetMode = 'surface';
      this.silhouetteTargetFactor = 1.0;
    }
  }

  /**
   * 表示レイヤー（silhouette / organs / sanjiao / labels）の一括設定
   * @param {{silhouette?:boolean, organs?:boolean, sanjiao?:boolean, labels?:boolean}} layers
   */
  setLayerVisibility(layers = {}) {
    if (typeof layers.silhouette === 'boolean') {
      this.silhouetteGroup.visible = layers.silhouette;
    }
    if (typeof layers.organs === 'boolean') {
      this.organsGroup.visible = layers.organs;
    }
    if (typeof layers.sanjiao === 'boolean') {
      this.sanjiaoGroup.visible = layers.sanjiao;
    }
    if (typeof layers.labels === 'boolean') {
      this.labelLayerGroup.visible = layers.labels;
    }
  }

  /**
   * すべての臓腑・三焦エリアの発光状態をリセット
   */
  clearOrganHighlights() {
    for (const entry of this.organRegistry.values()) {
      entry.targetMode = 'none';
      entry.targetIntensity = 1.0;
    }
  }

  /**
   * 指定臓腑（または 'sanjiao' / 配列）を発光ハイライト
   * @param {string|string[]|null} organKey
   * @param {'belong'|'luo'|'none'} [mode='belong']
   * @param {number} [intensity=1.0]
   */
  highlightOrgan(organKey, mode = 'belong', intensity = 1.0) {
    if (!organKey) return;
    const keys = Array.isArray(organKey) ? organKey : [organKey];

    for (const key of keys) {
      if (key === 'sanjiao') {
        for (const sjKey of ['sanjiao_upper', 'sanjiao_middle', 'sanjiao_lower']) {
          this.highlightOrgan(sjKey, mode, intensity);
        }
        continue;
      }
      const entry = this.organRegistry.get(key);
      if (!entry) continue;
      entry.targetMode = mode;
      entry.targetIntensity = intensity;
    }
  }

  /**
   * 臓腑のアンカー座標を THREE.Vector3 で取得
   * @param {string} organKey
   * @returns {THREE.Vector3|null}
   */
  getOrganWorldCenter(organKey) {
    const anchor = ORGAN_ANCHORS[organKey];
    if (!anchor?.center) return null;
    return new THREE.Vector3(...anchor.center);
  }

  /**
   * カメラプリセットへ滑らかに移動
   * @param {string|{position:number[], target:number[]}} presetOrId
   * @param {boolean} [immediate=false]
   */
  focusCameraPreset(presetOrId, immediate = false) {
    const preset = typeof presetOrId === 'string'
      ? CAMERA_PRESETS.find((p) => p.id === presetOrId)
      : presetOrId;
    if (!preset) return;

    const toPos = new THREE.Vector3(...preset.position);
    const toTarget = new THREE.Vector3(...preset.target);

    if (immediate) {
      this.cameraAnim = null;
      this.camera.position.copy(toPos);
      this.controls.target.copy(toTarget);
      this.controls.update();
      return;
    }

    this.cameraAnim = {
      fromPos: this.camera.position.clone(),
      toPos,
      fromTarget: this.controls.target.clone(),
      toTarget,
      elapsed: 0,
      duration: 0.85,
    };
  }

  /**
   * 任意の3D座標へカメラを滑らかにフォーカス（自動追従用）
   * @param {THREE.Vector3|[number,number,number]} targetPoint
   * @param {THREE.Vector3|[number,number,number]} [offset=[0.26, 0.08, 0.72]]
   * @param {boolean} [immediate=false]
   */
  focusCameraOnPoint(targetPoint, offset = [0.26, 0.08, 0.72], immediate = false) {
    const tgt = Array.isArray(targetPoint)
      ? new THREE.Vector3(...targetPoint)
      : targetPoint.clone();
    const off = Array.isArray(offset)
      ? new THREE.Vector3(...offset)
      : offset.clone();

    this.focusCameraPreset(
      {
        position: [tgt.x + off.x, tgt.y + off.y, tgt.z + off.z],
        target: [tgt.x, tgt.y, tgt.z],
      },
      immediate
    );
  }

  /**
   * フレーム更新コールバック登録（flow_engine.js 用）
   * @param {(dt:number, elapsed:number) => void} cb
   * @returns {() => void} unsubscribe
   */
  onUpdate(cb) {
    this.updateCallbacks.add(cb);
    return () => this.updateCallbacks.delete(cb);
  }

  _updateInternalState(dt, elapsed) {
    // 1. 人体シルエット透過度の滑らかな補間（体内流注時はさらに透視状態へ）
    const targetFactor = this.silhouetteTargetFactor ?? (this.silhouetteTargetMode === 'internal' ? 0.0 : 1.0);
    this.silhouetteAlphaFactor = THREE.MathUtils.lerp(
      this.silhouetteAlphaFactor,
      targetFactor,
      Math.min(1, dt * 6.5)
    );
    const f = this.silhouetteAlphaFactor;
    this.xrayMaterial.uniforms.uOpacity.value = THREE.MathUtils.lerp(0.018, 0.125, f);
    this.xrayMaterial.uniforms.uRimStrength.value = THREE.MathUtils.lerp(0.22, 0.50, f);
    this.spineMaterial.opacity = THREE.MathUtils.lerp(0.20, 0.13, f);

    // 2. 臓腑・三焦の発光アニメーション更新
    const pulse = 0.90 + 0.10 * Math.sin(elapsed * 4.2);
    for (const entry of this.organRegistry.values()) {
      let targetEmissive = entry.baseEmissive;
      let targetOpacity = entry.baseOpacity;

      if (entry.targetMode === 'belong') {
        targetEmissive = entry.belongEmissive * entry.targetIntensity * pulse;
        targetOpacity = Math.min(entry.maxOpacity, entry.baseOpacity + 0.18);
      } else if (entry.targetMode === 'luo') {
        targetEmissive = entry.luoEmissive * entry.targetIntensity * (0.94 + 0.06 * Math.sin(elapsed * 3.0));
        targetOpacity = Math.min(entry.maxOpacity, entry.baseOpacity + 0.10);
      } else if (entry.targetMode === 'pass') {
        targetEmissive = entry.passEmissive * entry.targetIntensity * (0.95 + 0.05 * Math.sin(elapsed * 2.5));
        targetOpacity = Math.min(entry.maxOpacity, entry.baseOpacity + 0.06);
      }

      for (const mat of entry.materials) {
        const emScale = mat.userData?.emissiveScale ?? 1.0;
        const opScale = mat.userData?.opacityScale ?? 1.0;
        if (typeof mat.emissiveIntensity === 'number') {
          mat.emissiveIntensity = THREE.MathUtils.lerp(
            mat.emissiveIntensity,
            targetEmissive * emScale,
            Math.min(1, dt * 8)
          );
        }
        if (typeof mat.opacity === 'number') {
          const isShell = entry.id.startsWith('sanjiao_') && mat === entry.meshes[0]?.material;
          const desiredOp = isShell
            ? (entry.targetMode === 'none' ? 0.05 : entry.targetMode === 'belong' ? 0.18 : 0.11)
            : THREE.MathUtils.clamp(targetOpacity * opScale, 0, 0.96);
          mat.opacity = THREE.MathUtils.lerp(mat.opacity, desiredOp, Math.min(1, dt * 8));
        }
      }
    }

    // 3. カメラ補間アニメーション
    if (this.cameraAnim) {
      this.cameraAnim.elapsed += dt;
      const rawT = Math.min(1, this.cameraAnim.elapsed / this.cameraAnim.duration);
      // easeInOutCubic
      const easeT = rawT < 0.5
        ? 4 * rawT * rawT * rawT
        : 1 - Math.pow(-2 * rawT + 2, 3) / 2;

      this.camera.position.lerpVectors(this.cameraAnim.fromPos, this.cameraAnim.toPos, easeT);
      this.controls.target.lerpVectors(this.cameraAnim.fromTarget, this.cameraAnim.toTarget, easeT);
      if (rawT >= 1) {
        this.cameraAnim = null;
      }
    }

    this.controls.update();
  }

  render() {
    if (this.disposed) return;
    const dt = Math.min(this.clock.getDelta(), 0.05);
    const elapsed = this.clock.elapsedTime;

    this._updateInternalState(dt, elapsed);
    for (const cb of this.updateCallbacks) {
      cb(dt, elapsed);
    }

    this.composer.render();
  }

  start() {
    if (this.rafId !== null || this.disposed) return;
    const tick = () => {
      if (this.disposed) return;
      this.rafId = requestAnimationFrame(tick);
      this.render();
    };
    this.rafId = requestAnimationFrame(tick);
  }

  stop() {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  resize() {
    if (this.disposed) return;
    const width = Math.max(this.container.clientWidth || window.innerWidth, 1);
    const height = Math.max(this.container.clientHeight || window.innerHeight, 1);

    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();

    this.renderer.setSize(width, height);
    this.composer.setSize(width, height);
    this.bloomPass.setSize(width, height);
  }

  dispose() {
    this.disposed = true;
    this.stop();

    if (this._resizeObserver) {
      this._resizeObserver.disconnect();
    } else {
      window.removeEventListener('resize', this._handleResize);
    }

    this.controls.dispose();
    this.scene.traverse((obj) => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
        else obj.material.dispose();
      }
    });
    this.composer.dispose();
    this.renderer.dispose();
    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}

/**
 * ファクトリ関数
 * @param {HTMLElement} container
 * @param {object} [options]
 * @returns {AnatomyScene}
 */
export function createAnatomyScene(container, options = {}) {
  return new AnatomyScene(container, options);
}
