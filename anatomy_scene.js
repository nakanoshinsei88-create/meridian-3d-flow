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
  // 9. 肝 (liver)
  // --------------------------------------------------------------------------
  {
    const anchor = ORGAN_ANCHORS.liver;
    const g = new THREE.Group();
    g.name = 'organ-liver';
    const mat = makeOrganMaterial(anchor.color, { opacity: 0.72, emissiveIntensity: 0.14 });

    // 右葉中心(-X)から正中を越えて左葉(+X)へ楔形に伸びる
    const liverMesh = new THREE.Mesh(
      createTaperedTubeGeometry(
        [
          [-0.096, 0.258, 0.018],
          [-0.068, 0.285, 0.030],
          [-0.025, 0.298, 0.038],
          [0.024, 0.298, 0.040],
        ],
        (t) => sampleStops([[0.028, 0.032], [0.042, 0.046], [0.032, 0.036], [0.014, 0.018]], t),
        22,
        16,
        true
      ),
      mat
    );
    g.add(liverMesh);

    organsGroup.add(g);
    registerOrgan('liver', g, [liverMesh], { baseEmissive: 0.14, baseOpacity: 0.72 });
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
  // 11. 大腸 (large_intestine) — 盲腸嚢・虫垂・回盲部・3条の結腸ヒモ・3方向ハウストラ・左右結腸曲・直腸膨大部
  // --------------------------------------------------------------------------
  {
    const anchor = ORGAN_ANCHORS.large_intestine;
    const g = new THREE.Group();
    g.name = 'organ-large_intestine';

    const tagMat = (mat, emissiveScale, opacityScale) => {
      mat.userData.emissiveScale = emissiveScale;
      mat.userData.opacityScale = opacityScale;
      return mat;
    };

    const colonWallMat = tagMat(
      makeOrganMaterial(anchor.color, {
        opacity: 0.56,
        emissiveIntensity: 0.10,
        roughness: 0.44,
        metalness: 0.04,
        depthWrite: false,
      }),
      0.72,
      0.88
    );
    const lumenMat = tagMat(
      makeOrganMaterial(0x94a3b8, {
        opacity: 0.22,
        emissiveIntensity: 0.06,
        roughness: 0.34,
        metalness: 0.02,
        depthWrite: false,
      }),
      0.40,
      0.36
    );
    const taeniaMat = tagMat(
      makeOrganMaterial(0xf1f5f9, {
        opacity: 0.68,
        emissiveIntensity: 0.12,
        roughness: 0.36,
        metalness: 0.06,
        depthWrite: false,
      }),
      0.86,
      1.0
    );
    const appendageMat = tagMat(
      makeOrganMaterial(0xcbd5e1, {
        opacity: 0.60,
        emissiveIntensity: 0.10,
        roughness: 0.46,
        metalness: 0.04,
        depthWrite: false,
      }),
      0.66,
      0.90
    );
    const vesselMat = tagMat(
      makeOrganMaterial(0xf43f5e, {
        opacity: 0.24,
        emissiveIntensity: 0.06,
        roughness: 0.42,
        metalness: 0.05,
        depthWrite: false,
      }),
      0.28,
      0.38
    );

    const smooth01 = (x) => {
      const t = THREE.MathUtils.clamp(x, 0, 1);
      return t * t * (3 - 2 * t);
    };

    // 解剖学的正位: 右結腸曲(肝曲)は低く前方、左結腸曲(脾曲)は高く後方、横行結腸は前下方へ緩やかに下垂
    const colonPts = [
      [-0.077, 0.018, 0.030],  // 盲腸底（cecal pole）
      [-0.078, 0.048, 0.033],  // 盲腸体・回盲部
      [-0.081, 0.102, 0.030],  // 上行結腸中部
      [-0.082, 0.148, 0.032],  // 上行結腸上部
      [-0.076, 0.168, 0.042],  // 右結腸曲（肝曲）
      [-0.048, 0.169, 0.064],  // 横行結腸右部
      [0.000, 0.163, 0.071],   // 横行結腸中央（緩やかな前下垂）
      [0.048, 0.177, 0.062],   // 横行結腸左部（小腸係蹄からクリアランス確保）
      [0.084, 0.191, 0.024],   // 左結腸曲（脾曲）
      [0.086, 0.148, 0.022],   // 下行結腸上部
      [0.084, 0.095, 0.023],   // 下行結腸中部
      [0.076, 0.048, 0.030],   // 下行〜S状結腸移行部
      [0.050, 0.034, 0.039],   // S状結腸外側係蹄
      [0.024, 0.024, 0.032],   // S状結腸内側係蹄（左尿管の前方をクリアに跨ぐ）
      [0.006, 0.006, -0.006],  // 直腸S状結腸移行部
      [0.000, -0.015, -0.026], // 直腸上部
      [0.000, -0.034, -0.028], // 直腸膨大部（rectal ampulla）
      [0.000, -0.050, -0.024], // 直腸下部
      [0.000, -0.063, -0.028], // 肛門管
    ];

    const colonCurve = new THREE.CatmullRomCurve3(
      colonPts.map((p) => new THREE.Vector3(p[0], p[1], p[2])),
      false,
      'catmullrom',
      0.5
    );

    // Parallel-transport frames を高密度に前計算し、本体・内腔・結腸ヒモ・虫垂・辺縁動脈で完全共用
    const frameDivs = 160;
    const colonCenters = [];
    const colonTangents = [];
    const colonNormals = [];
    const colonBinormals = [];
    for (let i = 0; i <= frameDivs; i++) {
      const u = i / frameDivs;
      colonCenters.push(colonCurve.getPointAt(u));
      colonTangents.push(colonCurve.getTangentAt(u).normalize());
    }
    const colonInitN = new THREE.Vector3()
      .crossVectors(colonTangents[0], new THREE.Vector3(0, 0, 1))
      .normalize();
    const colonInitB = new THREE.Vector3()
      .crossVectors(colonTangents[0], colonInitN)
      .normalize();
    colonNormals.push(colonInitN);
    colonBinormals.push(colonInitB);
    for (let i = 1; i <= frameDivs; i++) {
      const prevT = colonTangents[i - 1];
      const currT = colonTangents[i];
      const axis = new THREE.Vector3().crossVectors(prevT, currT);
      const currN = colonNormals[i - 1].clone();
      if (axis.lengthSq() > 1e-8) {
        axis.normalize();
        const angle = Math.acos(THREE.MathUtils.clamp(prevT.dot(currT), -1, 1));
        currN.applyAxisAngle(axis, angle);
      }
      currN.normalize();
      colonNormals.push(currN);
      colonBinormals.push(new THREE.Vector3().crossVectors(currT, currN).normalize());
    }

    const sampleColonFrame = (u) => {
      const scaled = THREE.MathUtils.clamp(u, 0, 1) * frameDivs;
      const i0 = Math.min(frameDivs - 1, Math.floor(scaled));
      const frac = scaled - i0;
      const center = new THREE.Vector3().lerpVectors(colonCenters[i0], colonCenters[i0 + 1], frac);
      const T = new THREE.Vector3().lerpVectors(colonTangents[i0], colonTangents[i0 + 1], frac).normalize();
      const N = new THREE.Vector3().lerpVectors(colonNormals[i0], colonNormals[i0 + 1], frac).normalize();
      const B = new THREE.Vector3().lerpVectors(colonBinormals[i0], colonBinormals[i0 + 1], frac).normalize();
      return { center, T, N, B };
    };

    // 口径プロファイル [rxScaleBasis, rzScaleBasis]: 盲腸最大 → 下行/S状へ逓減 → 直腸膨大部でやや扁平拡張 → 肛門管
    const caliberStops = [
      [0.0220, 0.0210], // u=0.00 盲腸底付近
      [0.0218, 0.0205], // u=0.09 上行結腸下部
      [0.0195, 0.0185], // u=0.18 上行結腸上部
      [0.0182, 0.0176], // u=0.27 右結腸曲
      [0.0172, 0.0168], // u=0.36 横行結腸右
      [0.0168, 0.0164], // u=0.45 横行結腸中央
      [0.0160, 0.0156], // u=0.54 左結腸曲
      [0.0152, 0.0148], // u=0.64 下行結腸
      [0.0142, 0.0138], // u=0.73 S状結腸前半
      [0.0134, 0.0128], // u=0.82 S状結腸後半
      [0.0128, 0.0118], // u=0.89 直腸S状移行部
      [0.0166, 0.0132], // u=0.94 直腸膨大部（前後やや扁平）
      [0.0080, 0.0074], // u=1.00 肛門管
    ];

    // 3条の結腸ヒモの位相基準角（初期N=+X medial, B=-Z posterior のため -π/2 が前面自由ヒモ）
    const taeniaPhaseAt = (u) => -Math.PI * 0.5 + 0.16 * Math.sin(u * Math.PI * 1.4);
    const haustraCount = 26;

    const evalColonSurfaceRadius = (u, theta, opts = {}) => {
      const {
        scale = 1.0,
        haustraScale = 1.0,
        radialBias = 0.0,
        pinchScale = 1.0,
      } = opts;
      const basePair = sampleStops(caliberStops, u);
      const baseR = (basePair[0] + basePair[1]) * 0.5;
      const anisoX = basePair[0] / baseR;
      const anisoZ = basePair[1] / baseR;
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);

      // 盲腸底と肛門管端の滑らかな丸み閉鎖
      const cecalDome = u < 0.042 ? Math.pow(Math.max(0, Math.sin((u / 0.042) * Math.PI * 0.5)), 0.62) : 1.0;
      const analDome = u > 0.982 ? Math.pow(Math.max(0, Math.sin(((1.0 - u) / 0.018) * Math.PI * 0.5)), 0.42) : 1.0;
      const endDome = cecalDome * analDome;

      // ハウストラは盲腸〜S状結腸で顕著、直腸S状移行部以降は消失
      const hMask =
        haustraScale *
        smooth01((u - 0.015) / 0.035) *
        (1.0 - smooth01((u - 0.72) / 0.14));

      const baseAng = taeniaPhaseAt(u);
      const psi = 3 * (theta - baseAng);
      const taeniaPinch = Math.pow(0.5 + 0.5 * Math.cos(psi), 6.0);
      const pouchMask = 1.0 - Math.pow(0.5 + 0.5 * Math.cos(psi), 1.6);

      // 連続的な軽微位相ずらしで半月ヒダを自然な斜走感にしつつ継ぎ目を回避
      const phaseS = u * Math.PI * 2 * haustraCount + 0.32 * Math.sin(theta - baseAng);
      const wave01 = 0.5 - 0.5 * Math.cos(phaseS);
      const pouchShape = Math.pow(wave01 + 0.025, 0.56) - 0.12;

      const ampScale = baseR / 0.0185;
      const pouchBulge = 0.0036 * ampScale * hMask * pouchMask * Math.max(0, pouchShape);
      const semilunarCrease = -0.0020 * ampScale * hMask * (1.0 - wave01) * (0.42 + 0.58 * pouchMask);
      const taeniaFurrow = -0.0024 * pinchScale * ampScale * hMask * taeniaPinch;

      // 直腸膨大部のわずかな横ヒダ（Houston's valves）凹凸ヒント
      let rectalFoldIndent = 0.0;
      if (u > 0.86 && u < 0.965 && haustraScale > 0) {
        const fold1 = Math.exp(-Math.pow((u - 0.892) / 0.010, 2)) * Math.max(0, cosT);
        const fold2 = Math.exp(-Math.pow((u - 0.924) / 0.010, 2)) * Math.max(0, -cosT);
        const fold3 = Math.exp(-Math.pow((u - 0.952) / 0.009, 2)) * Math.max(0, cosT);
        rectalFoldIndent = -0.0014 * (fold1 + 1.2 * fold2 + 0.85 * fold3);
      }

      const rCore = baseR * endDome + (pouchBulge + semilunarCrease + taeniaFurrow + rectalFoldIndent) * endDome;
      const rFinal = Math.max(0.0004, rCore * scale + radialBias * endDome);
      return [rFinal * anisoX, rFinal * anisoZ];
    };

    const sampleColonSurface = (u, theta, opts = {}) => {
      const { center, N, B } = sampleColonFrame(u);
      const [rx, rz] = evalColonSurfaceRadius(u, theta, opts);
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);
      return [
        center.x + N.x * cosT * rx + B.x * sinT * rz,
        center.y + N.y * cosT * rx + B.y * sinT * rz,
        center.z + N.z * cosT * rx + B.z * sinT * rz,
      ];
    };

    const buildClosedColonLoft = (uSegs, vSegs, opts = {}) => {
      const cols = vSegs + 1;
      const positions = [];
      const uvs = [];
      const indices = [];

      const startPt = colonCenters[0];
      const endPt = colonCenters[frameDivs];

      // 始端極（盲腸底）
      for (let j = 0; j <= vSegs; j++) {
        positions.push(startPt.x, startPt.y, startPt.z);
        uvs.push(j / vSegs, 0);
      }
      // 中間リング
      for (let i = 1; i < uSegs; i++) {
        const u = i / uSegs;
        for (let j = 0; j <= vSegs; j++) {
          const v = j / vSegs;
          const theta = v * Math.PI * 2;
          const p = sampleColonSurface(u, theta, opts);
          positions.push(p[0], p[1], p[2]);
          uvs.push(v, u);
        }
      }
      // 終端極（肛門管）
      for (let j = 0; j <= vSegs; j++) {
        positions.push(endPt.x, endPt.y, endPt.z);
        uvs.push(j / vSegs, 1);
      }

      for (let i = 0; i < uSegs; i++) {
        for (let j = 0; j < vSegs; j++) {
          const a = i * cols + j;
          const b = (i + 1) * cols + j;
          const c = (i + 1) * cols + (j + 1);
          const d = i * cols + (j + 1);
          if (i > 0) indices.push(a, d, b);
          if (i < uSegs - 1) indices.push(b, d, c);
        }
      }

      // 符号付き体積チェックで外向きワインディングを保証
      let signedVol6 = 0;
      for (let i = 0; i < indices.length; i += 3) {
        const ia = indices[i] * 3, ib = indices[i + 1] * 3, ic = indices[i + 2] * 3;
        signedVol6 +=
          positions[ia] * (positions[ib + 1] * positions[ic + 2] - positions[ib + 2] * positions[ic + 1]) +
          positions[ia + 1] * (positions[ib + 2] * positions[ic] - positions[ib] * positions[ic + 2]) +
          positions[ia + 2] * (positions[ib] * positions[ic + 1] - positions[ib + 1] * positions[ic]);
      }
      if (signedVol6 < 0) {
        for (let i = 0; i < indices.length; i += 3) {
          const tmp = indices[i + 1];
          indices[i + 1] = indices[i + 2];
          indices[i + 2] = tmp;
        }
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
      geo.setIndex(indices);
      geo.computeVertexNormals();

      // 周方向シームと両極点の法線を平均化
      const nAttr = geo.attributes.normal;
      for (let i = 1; i < uSegs; i++) {
        const i0 = i * cols;
        const i1 = i * cols + vSegs;
        const nx = nAttr.getX(i0) + nAttr.getX(i1);
        const ny = nAttr.getY(i0) + nAttr.getY(i1);
        const nz = nAttr.getZ(i0) + nAttr.getZ(i1);
        const len = Math.hypot(nx, ny, nz) || 1;
        nAttr.setXYZ(i0, nx / len, ny / len, nz / len);
        nAttr.setXYZ(i1, nx / len, ny / len, nz / len);
      }
      for (const rowOffset of [0, uSegs * cols]) {
        let nx = 0, ny = 0, nz = 0;
        for (let j = 0; j < vSegs; j++) {
          nx += nAttr.getX(rowOffset + j);
          ny += nAttr.getY(rowOffset + j);
          nz += nAttr.getZ(rowOffset + j);
        }
        const len = Math.hypot(nx, ny, nz) || 1;
        nx /= len; ny /= len; nz /= len;
        for (let j = 0; j <= vSegs; j++) {
          nAttr.setXYZ(rowOffset + j, nx, ny, nz);
        }
      }
      nAttr.needsUpdate = true;
      return geo;
    };

    const meshes = [];

    // 1. 半透明外膜・ハウストラ結腸壁（3方向膨起＋半月ヒダ＋盲腸丸底＋直腸膨大部）
    const colonMainMesh = new THREE.Mesh(
      buildClosedColonLoft(144, 28, { scale: 1.0, haustraScale: 1.0, pinchScale: 1.0 }),
      colonWallMat
    );
    colonMainMesh.name = 'colon-main-haustra';
    colonMainMesh.renderOrder = 2;
    g.add(colonMainMesh);
    meshes.push(colonMainMesh);

    // 2. 内腔コア（壁厚と陰影の奥行きを表現する半透明コア）
    const colonLumenMesh = new THREE.Mesh(
      buildClosedColonLoft(72, 14, { scale: 0.58, haustraScale: 0.22, pinchScale: 0.3 }),
      lumenMat
    );
    colonLumenMesh.name = 'colon-lumen-core';
    colonLumenMesh.renderOrder = 1;
    g.add(colonLumenMesh);
    meshes.push(colonLumenMesh);

    // 3. 3条の結腸ヒモ（自由ヒモ・腸間膜ヒモ・大網ヒモ）— 盲腸底付近に収束し直腸S状移行部で消失
    const taeniaDefs = [
      { name: 'colon-taenia-libera', offset: 0 },
      { name: 'colon-taenia-mesocolica', offset: (Math.PI * 2) / 3 },
      { name: 'colon-taenia-omentalis', offset: (Math.PI * 4) / 3 },
    ];
    for (const def of taeniaDefs) {
      const uStart = 0.014;
      const uEnd = 0.845;
      const segs = 112;
      const ribbonPts = [];
      for (let i = 0; i <= segs; i++) {
        const u = THREE.MathUtils.lerp(uStart, uEnd, i / segs);
        const theta = taeniaPhaseAt(u) + def.offset;
        ribbonPts.push(sampleColonSurface(u, theta, { scale: 1.0, haustraScale: 1.0, radialBias: 0.00055 }));
      }
      const ribbonMesh = new THREE.Mesh(
        createTaperedTubeGeometry(
          ribbonPts,
          (t) => {
            const fadeIn = smooth01(t / 0.05);
            const fadeOut = 1.0 - smooth01((t - 0.86) / 0.14);
            const w = (0.0018 * fadeIn * fadeOut) + 0.00035;
            return [w, w * 0.52];
          },
          104,
          6,
          true
        ),
        taeniaMat
      );
      ribbonMesh.name = def.name;
      ribbonMesh.renderOrder = 3;
      g.add(ribbonMesh);
      meshes.push(ribbonMesh);
    }

    // 4. 虫垂（vermiform appendix）— 盲腸底後内側の3ヒモ収束点付近から内下方へ緩やかに湾曲
    const appendixAnchor = sampleColonSurface(0.018, Math.PI * 0.16, { scale: 0.88, haustraScale: 0.25 });
    const appendixMesh = new THREE.Mesh(
      createTaperedTubeGeometry(
        [
          appendixAnchor,
          [-0.062, 0.016, 0.025],
          [-0.051, 0.008, 0.021],
          [-0.041, 0.006, 0.019],
          [-0.036, 0.010, 0.021],
        ],
        (t) => {
          const tipRound = t > 0.86 ? Math.sin(((1.0 - t) / 0.14) * Math.PI * 0.5) : 1.0;
          return sampleStops([0.0038, 0.0032, 0.0027, 0.0024, 0.0019], t) * Math.max(0.28, tipRound);
        },
        18,
        10,
        true
      ),
      appendageMat
    );
    appendixMesh.name = 'colon-cecal-appendix';
    appendixMesh.renderOrder = 2;
    g.add(appendixMesh);
    meshes.push(appendixMesh);

    // 5. 回盲部接合カラー（既存 small_intestine 終端 [-0.055, 0.048, 0.034] と盲腸内側壁を連続接続）
    const ileocecalMesh = new THREE.Mesh(
      createTaperedTubeGeometry(
        [
          [-0.055, 0.048, 0.034],
          [-0.062, 0.048, 0.0335],
          [-0.070, 0.048, 0.0330],
        ],
        (t) => sampleStops([0.0114, 0.0104, 0.0128], t),
        10,
        12,
        true
      ),
      appendageMat
    );
    ileocecalMesh.name = 'colon-ileocecal-collar';
    ileocecalMesh.renderOrder = 2;
    g.add(ileocecalMesh);
    meshes.push(ileocecalMesh);

    // 6. 肛門括約筋カフリング（肛門管遠位の輪状構造ヒント・接線方向に厳密直交配置）
    const analU = 0.985;
    const analFrame = sampleColonFrame(analU);
    const [analRx, analRz] = evalColonSurfaceRadius(analU, 0, { scale: 1.0, haustraScale: 0.0 });
    const sphincterR = (analRx + analRz) * 0.5 + 0.0005;
    const sphincterMesh = new THREE.Mesh(new THREE.TorusGeometry(sphincterR, 0.0015, 8, 22), appendageMat);
    sphincterMesh.name = 'colon-anal-sphincter';
    sphincterMesh.position.copy(analFrame.center);
    // TorusGeometry の法線 (+Z) を肛門管接線 (-T: 前上方) へ正確に一致させる
    sphincterMesh.rotation.x = -Math.PI * 0.5 + Math.atan2(-analFrame.T.z, -analFrame.T.y);
    sphincterMesh.renderOrder = 2;
    g.add(sphincterMesh);
    meshes.push(sphincterMesh);

    // 7. 辺縁動脈ヒント（腸間膜根方向への射影で内側凹面に沿う細い走行を安定維持）
    const mesenteryRoot = new THREE.Vector3(0.0, 0.105, 0.012);
    const vesselPts = [];
    const vesselSamples = 56;
    for (let i = 0; i <= vesselSamples; i++) {
      const u = THREE.MathUtils.lerp(0.048, 0.705, i / vesselSamples);
      const { center, N, B } = sampleColonFrame(u);
      const toRoot = mesenteryRoot.clone().sub(center);
      const nComp = toRoot.dot(N);
      const bComp = toRoot.dot(B);
      const thetaInner = Math.atan2(bComp, nComp);
      const [rx, rz] = evalColonSurfaceRadius(u, thetaInner, {
        scale: 1.0,
        haustraScale: 0.45,
      });
      const dirX = N.x * Math.cos(thetaInner) + B.x * Math.sin(thetaInner);
      const dirY = N.y * Math.cos(thetaInner) + B.y * Math.sin(thetaInner);
      const dirZ = N.z * Math.cos(thetaInner) + B.z * Math.sin(thetaInner);
      const dist = Math.hypot(rx * Math.cos(thetaInner), rz * Math.sin(thetaInner)) + 0.0038;
      vesselPts.push([center.x + dirX * dist, center.y + dirY * dist, center.z + dirZ * dist]);
    }
    const marginalVesselMesh = new THREE.Mesh(
      createTaperedTubeGeometry(
        vesselPts,
        (t) => sampleStops([0.00095, 0.00115, 0.00105, 0.00080], t),
        56,
        6,
        true
      ),
      vesselMat
    );
    marginalVesselMesh.name = 'colon-marginal-vessel';
    marginalVesselMesh.renderOrder = 3;
    g.add(marginalVesselMesh);
    meshes.push(marginalVesselMesh);

    organsGroup.add(g);
    registerOrgan('large_intestine', g, meshes, {
      baseEmissive: 0.12,
      baseOpacity: 0.62,
      maxOpacity: 0.86,
      luoEmissive: 0.42,
      belongEmissive: 0.92,
    });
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
  // 14. 膀胱 (bladder) — 四面体様膀胱体・膀胱尖・尿膜管索・膀胱三角・壁内尿管接合・膀胱頸/尿道起始部
  // --------------------------------------------------------------------------
  {
    const anchor = ORGAN_ANCHORS.bladder;
    const g = new THREE.Group();
    g.name = 'organ-bladder';

    const tagMat = (mat, emissiveScale, opacityScale) => {
      mat.userData.emissiveScale = emissiveScale;
      mat.userData.opacityScale = opacityScale;
      return mat;
    };

    const detrusorMat = tagMat(
      makeOrganMaterial(anchor.color, {
        opacity: 0.56,
        emissiveIntensity: 0.14,
        roughness: 0.40,
        metalness: 0.05,
        depthWrite: false,
      }),
      0.82,
      0.74
    );
    const lumenMat = tagMat(
      makeOrganMaterial(0x93c5fd, {
        opacity: 0.14,
        emissiveIntensity: 0.08,
        roughness: 0.25,
        metalness: 0.0,
        depthWrite: false,
      }),
      0.38,
      0.22
    );
    const trigoneMat = tagMat(
      makeOrganMaterial(0xbae6fd, {
        opacity: 0.66,
        emissiveIntensity: 0.16,
        roughness: 0.34,
        metalness: 0.04,
        depthWrite: false,
      }),
      0.74,
      0.86
    );
    const junctionMat = tagMat(
      makeOrganMaterial(0x7dd3fc, {
        opacity: 0.58,
        emissiveIntensity: 0.13,
        roughness: 0.38,
        metalness: 0.05,
        depthWrite: false,
      }),
      0.62,
      0.78
    );
    const urethraMat = tagMat(
      makeOrganMaterial(0x3b82f6, {
        opacity: 0.56,
        emissiveIntensity: 0.12,
        roughness: 0.42,
        metalness: 0.06,
        depthWrite: false,
      }),
      0.56,
      0.72
    );
    const ligamentMat = tagMat(
      makeOrganMaterial(0x94a3b8, {
        opacity: 0.36,
        emissiveIntensity: 0.06,
        roughness: 0.62,
        metalness: 0.02,
        depthWrite: false,
      }),
      0.34,
      0.46
    );
    const vesselMat = tagMat(
      makeOrganMaterial(0x60a5fa, {
        opacity: 0.32,
        emissiveIntensity: 0.08,
        roughness: 0.44,
        metalness: 0.06,
        depthWrite: false,
      }),
      0.38,
      0.44
    );

    /**
     * 閉ロフト BufferGeometry を生成し、符号付き体積による外向き法線保証および
     * 周方向シーム・両極点の法線平均化を行うヘルパー
     */
    const buildClosedBladderLoft = (uSegs, vSegs, samplePoint, southPole, northPole) => {
      const cols = uSegs + 1;
      const positions = [];
      const uvs = [];
      const indices = [];

      // 南極 (row 0)
      for (let s = 0; s <= uSegs; s++) {
        positions.push(southPole[0], southPole[1], southPole[2]);
        uvs.push(s / uSegs, 0);
      }
      // 中間リング (row 1..vSegs-1)
      for (let r = 1; r < vSegs; r++) {
        const v = r / vSegs;
        for (let s = 0; s <= uSegs; s++) {
          const u = s / uSegs;
          const p = samplePoint(u, v);
          positions.push(p[0], p[1], p[2]);
          uvs.push(u, v);
        }
      }
      // 北極 (row vSegs)
      for (let s = 0; s <= uSegs; s++) {
        positions.push(northPole[0], northPole[1], northPole[2]);
        uvs.push(s / uSegs, 1);
      }

      for (let r = 0; r < vSegs; r++) {
        for (let s = 0; s < uSegs; s++) {
          const a = r * cols + s;
          const b = (r + 1) * cols + s;
          const c = (r + 1) * cols + (s + 1);
          const d = r * cols + (s + 1);
          if (r > 0) indices.push(a, d, b);
          if (r < vSegs - 1) indices.push(b, d, c);
        }
      }

      // 符号付き体積チェックで外向きワインディングを保証
      let signedVol6 = 0;
      for (let i = 0; i < indices.length; i += 3) {
        const ia = indices[i] * 3;
        const ib = indices[i + 1] * 3;
        const ic = indices[i + 2] * 3;
        const ax = positions[ia], ay = positions[ia + 1], az = positions[ia + 2];
        const bx = positions[ib], by = positions[ib + 1], bz = positions[ib + 2];
        const cx = positions[ic], cy = positions[ic + 1], cz = positions[ic + 2];
        signedVol6 += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
      }
      if (signedVol6 < 0) {
        for (let i = 0; i < indices.length; i += 3) {
          const tmp = indices[i + 1];
          indices[i + 1] = indices[i + 2];
          indices[i + 2] = tmp;
        }
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
      geo.setIndex(indices);
      geo.computeVertexNormals();

      // 周方向シーム法線の平均化
      const nAttr = geo.attributes.normal;
      for (let r = 1; r < vSegs; r++) {
        const i0 = r * cols;
        const i1 = r * cols + uSegs;
        const nx = nAttr.getX(i0) + nAttr.getX(i1);
        const ny = nAttr.getY(i0) + nAttr.getY(i1);
        const nz = nAttr.getZ(i0) + nAttr.getZ(i1);
        const len = Math.hypot(nx, ny, nz) || 1;
        nAttr.setXYZ(i0, nx / len, ny / len, nz / len);
        nAttr.setXYZ(i1, nx / len, ny / len, nz / len);
      }
      // 両極点の法線を平均化して極のピンチ継ぎ目を解消
      for (const rowOffset of [0, vSegs * cols]) {
        let nx = 0, ny = 0, nz = 0;
        for (let s = 0; s < uSegs; s++) {
          const idx = rowOffset + s;
          nx += nAttr.getX(idx);
          ny += nAttr.getY(idx);
          nz += nAttr.getZ(idx);
        }
        const len = Math.hypot(nx, ny, nz) || 1;
        nx /= len; ny /= len; nz /= len;
        for (let s = 0; s <= uSegs; s++) {
          nAttr.setXYZ(rowOffset + s, nx, ny, nz);
        }
      }
      nAttr.needsUpdate = true;
      return geo;
    };

    /**
     * 膀胱体の解剖学的プロファイル（scaleFactor で内腔シェルにも共用）
     * - 下端(v=0): 膀胱頸 (y=-0.062, z=0.0385)
     * - 中部: 後面(膀胱底)がやや扁平・前下側面が恥骨後面に沿ってすぼまる丸みを帯びた逆三角錐形
     * - 上部: 腹膜圧平を伴うドーム＋恥骨上縁方向へわずかに張り出す膀胱尖(apex)
     * - ORGAN_ANCHORS.bladder.center ([0, -0.04, 0.045]) を確実に内包しつつ恥骨結合(z=0.070)手前に収める
     */
    const sampleBladderPoint = (u, v, scale = 1.0, detrusorAmp = 0.00050) => {
      const phi = v * Math.PI;
      const sinP = Math.sin(phi);
      const theta = u * Math.PI * 2;
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);

      // 下端は膀胱頸へ滑らかに続く漏斗状の丸み、上端は穏やかなドーム
      const profile = Math.pow(Math.max(0, sinP), 0.78);
      const heightBias = 0.76 + 0.30 * Math.sin(v * Math.PI * 0.76);
      const baseRx = 0.0308 * profile * heightBias;
      // 恥骨結合内縁(z≈0.0674)と直腸前縁(z≈-0.0075)の双方に余裕を確保
      const baseRzFront = 0.0224 * profile * (0.80 + 0.25 * Math.pow(v, 0.70));
      const baseRzBack = 0.0230 * profile * (0.88 + 0.14 * Math.sin(v * Math.PI * 0.82));

      let rx = baseRx;
      let rz = sinT >= 0 ? baseRzFront : baseRzBack;

      // 膀胱底（後面）をわずかに扁平にし、直腸膀胱窩側の平滑な面を表現
      if (sinT < 0) {
        const backFlat = 1.0 - 0.12 * Math.pow(-sinT, 2.2) * Math.sin(v * Math.PI);
        rz *= backFlat;
      }

      // 前下側面（恥骨後面）を穏やかに三角形断面へ寄せる
      if (sinT > 0) {
        const frontTri = Math.pow(sinT, 1.5) * (1.0 - 0.08 * Math.abs(cosT));
        const neckPinch = 1.0 - 0.10 * (1.0 - v) * (1.0 - v);
        rz *= (0.95 + 0.05 * frontTri) * neckPinch;
      }

      // 左右尿管流入部（後上外側壁）のごく浅い肩状膨隆
      const ureterBand = Math.exp(-Math.pow((v - 0.66) / 0.14, 2));
      const ureterSide = Math.exp(-Math.pow((Math.abs(cosT) - 0.68) / 0.24, 2));
      const ureterBack = Math.max(0, -sinT - 0.15);
      const ureterBump = 0.0020 * ureterBand * ureterSide * ureterBack;

      // 前上部の膀胱尖（apex）を恥骨上縁方向へ穏やかに前方突出
      const apexBand = Math.exp(-Math.pow((v - 0.78) / 0.16, 2));
      const apexFront = Math.pow(Math.max(0, sinT), 2.2) * Math.exp(-Math.pow(cosT / 0.46, 2));
      const apexPullZ = 0.0046 * apexBand * apexFront;
      const apexPullY = 0.0020 * apexBand * apexFront;

      // 排尿筋束（detrusor）の微細な立体うねり
      const detrusorRipple =
        detrusorAmp *
        profile *
        (0.6 * Math.sin(theta * 6 + v * 5.0) + 0.4 * Math.sin(theta * 4 - v * 6.5));

      const x = (rx + ureterBump * 0.72 + detrusorRipple) * cosT;
      const zLocal = (rz + ureterBump * 0.58 + detrusorRipple * 0.85) * sinT + apexPullZ;

      // 中心線（膀胱頸から膀胱上面・膀胱尖へ向かう緩やかな前上傾）
      const centerZ = 0.0385 + 0.0036 * Math.pow(v, 1.30) + 0.0018 * Math.sin(v * Math.PI);
      const yBase = -0.0620 + 0.0510 * Math.pow(v, 0.94) + apexPullY;
      // 腹膜に覆われた膀胱上面の緩やかな圧平（dome）
      const domeFlatten = v > 0.72 ? -0.0042 * Math.pow((v - 0.72) / 0.28, 1.8) * (1.0 - 0.35 * apexFront) : 0;

      const py = yBase + domeFlatten;
      const pz = centerZ + zLocal;
      if (scale === 1.0) {
        return [x, py, pz];
      }
      // 重心からの均一縮小により内腔シェルを常に膀胱体内部へ完全収納
      const cx = 0.0;
      const cy = -0.0380;
      const cz = 0.0410;
      return [
        cx + (x - cx) * scale,
        cy + (py - cy) * scale,
        cz + (pz - cz) * scale,
      ];
    };

    const meshes = [];
    const bodySouthPole = [0, -0.0620, 0.0385];
    const bodyNorthPole = [0, -0.0152, 0.0421];

    // 1. 外側排尿筋シェル（膀胱体）
    const bodyGeo = buildClosedBladderLoft(
      36,
      26,
      (u, v) => sampleBladderPoint(u, v, 1.0, 0.00050),
      bodySouthPole,
      bodyNorthPole
    );
    const bodyMesh = new THREE.Mesh(bodyGeo, detrusorMat);
    bodyMesh.name = 'bladder-body-detrusor';
    bodyMesh.renderOrder = 2;
    g.add(bodyMesh);
    meshes.push(bodyMesh);

    // 2. 半透明内腔コア（筋層厚みと内部の膀胱三角の対比を強調）
    const lumenScale = 0.78;
    const lumenCenter = [0.0, -0.0380, 0.0410];
    const scalePole = (p) => [
      lumenCenter[0] + (p[0] - lumenCenter[0]) * lumenScale,
      lumenCenter[1] + (p[1] - lumenCenter[1]) * lumenScale,
      lumenCenter[2] + (p[2] - lumenCenter[2]) * lumenScale,
    ];
    const lumenGeo = buildClosedBladderLoft(
      24,
      18,
      (u, v) => sampleBladderPoint(u, v, lumenScale, 0.0),
      scalePole(bodySouthPole),
      scalePole(bodyNorthPole)
    );
    const lumenMesh = new THREE.Mesh(lumenGeo, lumenMat);
    lumenMesh.name = 'bladder-lumen-shell';
    lumenMesh.renderOrder = 1;
    g.add(lumenMesh);
    meshes.push(lumenMesh);

    // 3. 膀胱三角（平滑三角プレート）＋尿管間ヒダ（Mercier's bar）＋左右尿管口
    const trigoneTopL = [0.0122, -0.0298, 0.0268];
    const trigoneTopR = [-0.0122, -0.0298, 0.0268];
    const trigoneApex = [0.0, -0.0540, 0.0365];
    const trigoneGeo = (() => {
      const rows = 8;
      const thick = 0.0018;
      const pos = [];
      const uvs = [];
      const idx = [];
      const ringStarts = [];

      const evalTrig = (s, t, zOff) => {
        // s: 0 (top edge) -> 1 (inferior apex), t: 0 (R) -> 1 (L)
        const halfW = (1 - s) * trigoneTopL[0];
        const x = (t * 2 - 1) * halfW;
        const y = THREE.MathUtils.lerp(trigoneTopL[1], trigoneApex[1], s);
        // 膀胱底内面に沿ったわずかな後方湾曲
        const bow = Math.sin(s * Math.PI) * (1 - Math.abs(t * 2 - 1) * 0.45) * -0.0018;
        const z = THREE.MathUtils.lerp(trigoneTopL[2], trigoneApex[2], s) + bow + zOff;
        return [x, y, z];
      };

      // 前面(内腔側)と後面(筋壁側)の2層グリッド
      for (const layer of [0, 1]) {
        const zOff = layer === 0 ? thick * 0.5 : -thick * 0.5;
        ringStarts.push(pos.length / 3);
        for (let r = 0; r <= rows; r++) {
          const s = r / rows;
          const segs = Math.max(1, rows - r);
          for (let c = 0; c <= segs; c++) {
            const t = c / segs;
            const p = evalTrig(s, t, zOff);
            pos.push(p[0], p[1], p[2]);
            uvs.push(t, 1 - s);
          }
        }
      }

      const rowOffsets = (base) => {
        const offs = [];
        let cur = base;
        for (let r = 0; r <= rows; r++) {
          offs.push(cur);
          cur += Math.max(1, rows - r) + 1;
        }
        return offs;
      };
      const fOff = rowOffsets(ringStarts[0]);
      const bOff = rowOffsets(ringStarts[1]);

      // 前後面トライアングル
      for (let r = 0; r < rows; r++) {
        const topSegs = rows - r;
        for (let c = 0; c < topSegs; c++) {
          const fa = fOff[r] + c;
          const fb = fOff[r] + c + 1;
          const fc = fOff[r + 1] + c;
          idx.push(fa, fc, fb);
          const ba = bOff[r] + c;
          const bb = bOff[r] + c + 1;
          const bc = bOff[r + 1] + c;
          idx.push(ba, bb, bc);
          if (c < topSegs - 1) {
            const fd = fOff[r + 1] + c + 1;
            idx.push(fb, fc, fd);
            const bd = bOff[r + 1] + c + 1;
            idx.push(bb, bd, bc);
          }
        }
      }
      // 上辺（尿管間ヒダ側）
      for (let c = 0; c < rows; c++) {
        idx.push(fOff[0] + c, fOff[0] + c + 1, bOff[0] + c);
        idx.push(bOff[0] + c, fOff[0] + c + 1, bOff[0] + c + 1);
      }
      // 右側縁・左側縁
      for (let r = 0; r < rows; r++) {
        idx.push(fOff[r], bOff[r], fOff[r + 1]);
        idx.push(bOff[r], bOff[r + 1], fOff[r + 1]);
        const rLen = rows - r;
        const nLen = Math.max(1, rows - r - 1);
        idx.push(fOff[r] + rLen, fOff[r + 1] + nLen, bOff[r] + rLen);
        idx.push(bOff[r] + rLen, fOff[r + 1] + nLen, bOff[r + 1] + nLen);
      }

      // 符号付き体積チェック
      let signedVol6 = 0;
      for (let i = 0; i < idx.length; i += 3) {
        const ia = idx[i] * 3, ib = idx[i + 1] * 3, ic = idx[i + 2] * 3;
        signedVol6 +=
          pos[ia] * (pos[ib + 1] * pos[ic + 2] - pos[ib + 2] * pos[ic + 1]) +
          pos[ia + 1] * (pos[ib + 2] * pos[ic] - pos[ib] * pos[ic + 2]) +
          pos[ia + 2] * (pos[ib] * pos[ic + 1] - pos[ib + 1] * pos[ic]);
      }
      if (signedVol6 < 0) {
        for (let i = 0; i < idx.length; i += 3) {
          const tmp = idx[i + 1];
          idx[i + 1] = idx[i + 2];
          idx[i + 2] = tmp;
        }
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
      geo.setIndex(idx);
      geo.computeVertexNormals();
      return geo;
    })();
    const trigoneMesh = new THREE.Mesh(trigoneGeo, trigoneMat);
    trigoneMesh.name = 'bladder-trigone';
    trigoneMesh.renderOrder = 1;
    g.add(trigoneMesh);
    meshes.push(trigoneMesh);

    // 尿管間ヒダ（左右尿管口を結ぶ平滑な弧状隆起）
    const interuretericMesh = new THREE.Mesh(
      createTaperedTubeGeometry(
        [
          trigoneTopR,
          [-0.0055, -0.0308, 0.0258],
          [0.0, -0.0312, 0.0255],
          [0.0055, -0.0308, 0.0258],
          trigoneTopL,
        ],
        (t) => sampleStops([0.0014, 0.0011, 0.0010, 0.0011, 0.0014], t),
        16,
        8,
        true
      ),
      trigoneMat
    );
    interuretericMesh.name = 'bladder-interureteric-fold';
    interuretericMesh.renderOrder = 1;
    g.add(interuretericMesh);
    meshes.push(interuretericMesh);

    // 4. 左右尿管流入部（既存尿管終端 [±0.020, -0.025, 0.034] → 壁内斜走 → 尿管口）
    for (const side of [1, -1]) {
      const sideTag = side > 0 ? 'L' : 'R';
      const junctionMesh = new THREE.Mesh(
        createTaperedTubeGeometry(
          [
            [side * 0.0200, -0.0250, 0.0340],
            [side * 0.0178, -0.0266, 0.0308],
            [side * 0.0148, -0.0285, 0.0282],
            [side * 0.0122, -0.0298, 0.0268],
          ],
          (t) => sampleStops([0.0033, 0.0038, 0.0029, 0.0019], t),
          14,
          10,
          true
        ),
        junctionMat
      );
      junctionMesh.name = `bladder-ureter-junction-${sideTag}`;
      junctionMesh.renderOrder = 2;
      g.add(junctionMesh);
      meshes.push(junctionMesh);

      const orificeMesh = new THREE.Mesh(new THREE.TorusGeometry(0.0017, 0.0006, 6, 12), trigoneMat);
      orificeMesh.name = `bladder-ureteral-orifice-${sideTag}`;
      orificeMesh.position.set(side * 0.0122, -0.0298, 0.0273);
      orificeMesh.rotation.set(0.28, side * -0.45, 0);
      orificeMesh.scale.set(1.25, 0.72, 1.0);
      orificeMesh.renderOrder = 1;
      g.add(orificeMesh);
      meshes.push(orificeMesh);
    }

    // 5. 膀胱頸・内尿道括約筋リング・尿道起始部（膀胱底内側から段差なく連続）
    const urethraMesh = new THREE.Mesh(
      createTaperedTubeGeometry(
        [
          [0.0, -0.0568, 0.0382],
          [0.0, -0.0628, 0.0390],
          [0.0, -0.0728, 0.0408],
          [0.0, -0.0845, 0.0434],
        ],
        (t) => sampleStops([0.0056, 0.0049, 0.0041, 0.0033], t),
        18,
        14,
        true
      ),
      urethraMat
    );
    urethraMesh.name = 'bladder-neck-urethra';
    urethraMesh.renderOrder = 1;
    g.add(urethraMesh);
    meshes.push(urethraMesh);

    const sphincterRing = new THREE.Mesh(new THREE.TorusGeometry(0.0050, 0.0009, 8, 20), urethraMat);
    sphincterRing.name = 'bladder-internal-sphincter';
    sphincterRing.position.set(0.0, -0.0646, 0.0393);
    sphincterRing.rotation.x = Math.PI * 0.5 + 0.16;
    sphincterRing.renderOrder = 2;
    g.add(sphincterRing);
    meshes.push(sphincterRing);

    // 6. 正中臍索（尿膜管索）— 膀胱尖表面から前腹壁内面方向へ滑らかに連続
    const apexStart = sampleBladderPoint(0.25, 0.80, 1.0, 0.0);
    const urachusMesh = new THREE.Mesh(
      createTaperedTubeGeometry(
        [
          [apexStart[0], apexStart[1] - 0.0018, apexStart[2] - 0.0020],
          [0.0, -0.0115, 0.0652],
          [0.0, 0.0020, 0.0706],
          [0.0, 0.0145, 0.0742],
        ],
        (t) => sampleStops([0.0024, 0.0014, 0.0010, 0.0007], t),
        14,
        8,
        true
      ),
      ligamentMat
    );
    urachusMesh.name = 'bladder-urachus-ligament';
    urachusMesh.renderOrder = 2;
    g.add(urachusMesh);
    meshes.push(urachusMesh);

    // 7. 膀胱表面に密着させた左右外側膀胱静脈走行（sampleBladderPoint 参照で浮きゼロ）
    for (const side of [1, -1]) {
      const sideTag = side > 0 ? 'L' : 'R';
      const uStops = side > 0 ? [0.22, 0.14, 0.06, 0.01, -0.06] : [0.28, 0.36, 0.44, 0.49, 0.56];
      const vStops = [0.76, 0.62, 0.46, 0.30, 0.16];
      const veinPts = uStops.map((uVal, i) => {
        const uNorm = ((uVal % 1) + 1) % 1;
        const p = sampleBladderPoint(uNorm, vStops[i], 1.0, 0.00050);
        // 表面から +0.45mm 外側へオフセットして Z-fighting と埋没を同時回避
        const dx = p[0];
        const dy = p[1] + 0.0380;
        const dz = p[2] - 0.0410;
        const len = Math.hypot(dx, dy, dz) || 1;
        return [p[0] + (dx / len) * 0.00045, p[1] + (dy / len) * 0.00045, p[2] + (dz / len) * 0.00045];
      });
      const veinMesh = new THREE.Mesh(
        createTaperedTubeGeometry(
          veinPts,
          (t) => sampleStops([0.00050, 0.00078, 0.00088, 0.00072, 0.00052], t),
          18,
          6,
          true
        ),
        vesselMat
      );
      veinMesh.name = `bladder-vesical-vein-${sideTag}`;
      veinMesh.renderOrder = 3;
      g.add(veinMesh);
      meshes.push(veinMesh);
    }

    organsGroup.add(g);
    registerOrgan('bladder', g, meshes, {
      baseEmissive: 0.14,
      baseOpacity: 0.58,
      maxOpacity: 0.90,
      luoEmissive: 0.44,
      belongEmissive: 1.12,
    });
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
        const eScale = mat.userData?.emissiveScale ?? 1.0;
        const oScale = mat.userData?.opacityScale ?? 1.0;
        if (typeof mat.emissiveIntensity === 'number') {
          mat.emissiveIntensity = THREE.MathUtils.lerp(
            mat.emissiveIntensity,
            targetEmissive * eScale,
            Math.min(1, dt * 8)
          );
        }
        if (typeof mat.opacity === 'number') {
          const isShell = entry.id.startsWith('sanjiao_') && mat === entry.meshes[0]?.material;
          const desiredOp = isShell
            ? (entry.targetMode === 'none' ? 0.05 : entry.targetMode === 'belong' ? 0.18 : 0.11)
            : targetOpacity * oScale;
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
