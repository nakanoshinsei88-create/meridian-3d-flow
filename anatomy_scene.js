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
function createLoftedBodyGeometry(rings, radialSegments = 40) {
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

    for (let s = 0; s <= radialSegments; s++) {
      const u = s / radialSegments;
      const theta = u * Math.PI * 2;
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);

      const x = cx + ring.rx * cosT;
      const rz = sinT >= 0 ? ring.rzFront : ring.rzBack;
      let z = cz + rz * sinT;

      // 背面正中の軽い脊柱溝表現
      if (sinT < -0.5 && spineGroove > 0) {
        const backFactor = Math.pow((-sinT - 0.5) / 0.5, 2);
        z += spineGroove * backFactor;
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
      uBaseColor: { value: new THREE.Color(0x0f2742) },
      uRimColor: { value: new THREE.Color(0x5eead4) },
      uOpacity: { value: 0.10 },
      uRimStrength: { value: 0.56 },
      uRimPower: { value: 2.35 },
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

        vec3 color = mix(uBaseColor, uRimColor, clamp(fresnel * 1.15, 0.0, 1.0));
        float alpha = clamp(uOpacity + fresnel * uRimStrength, 0.0, 0.82);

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

  // 1. 体幹（骨盤底 y=-0.065 〜 頸部 y=0.69）
  const torsoRings = [
    { y: -0.065, rx: 0.118, rzFront: 0.078, rzBack: 0.088, spineGroove: 0.008 },
    { y: 0.00, rx: 0.155, rzFront: 0.095, rzBack: 0.095, spineGroove: 0.012 },
    { y: 0.08, rx: 0.146, rzFront: 0.100, rzBack: 0.088, spineGroove: 0.012 },
    { y: 0.18, rx: 0.136, rzFront: 0.110, rzBack: 0.084, spineGroove: 0.014 },
    { y: 0.28, rx: 0.142, rzFront: 0.112, rzBack: 0.088, spineGroove: 0.012 },
    { y: 0.38, rx: 0.156, rzFront: 0.115, rzBack: 0.094, spineGroove: 0.012 },
    { y: 0.45, rx: 0.164, rzFront: 0.118, rzBack: 0.096, spineGroove: 0.010 },
    { y: 0.52, rx: 0.168, rzFront: 0.092, rzBack: 0.094, spineGroove: 0.008 },
    { y: 0.57, rx: 0.138, rzFront: 0.064, rzBack: 0.078, spineGroove: 0.006 },
    { y: 0.60, rx: 0.062, rzFront: 0.056, rzBack: 0.058, cz: 0.004 },
    { y: 0.69, rx: 0.052, rzFront: 0.052, rzBack: 0.054, cz: 0.008 },
  ];
  const torsoMesh = new THREE.Mesh(createLoftedBodyGeometry(torsoRings, 44), xrayMat);
  torsoMesh.name = 'silhouette-torso';
  group.add(torsoMesh);

  // 2. 頭部・顔面・耳（y=0.685 〜 0.90）
  const headRings = [
    { y: 0.685, rx: 0.048, rzFront: 0.068, rzBack: 0.052, cz: 0.012 },
    { y: 0.725, rx: 0.062, rzFront: 0.084, rzBack: 0.064, cz: 0.008 },
    { y: 0.775, rx: 0.072, rzFront: 0.092, rzBack: 0.074, cz: 0.004 },
    { y: 0.825, rx: 0.074, rzFront: 0.088, rzBack: 0.078, cz: 0.000 },
    { y: 0.870, rx: 0.060, rzFront: 0.072, rzBack: 0.068, cz: -0.002 },
    { y: 0.900, rx: 0.014, rzFront: 0.016, rzBack: 0.016, cz: 0.000 },
  ];
  const headMesh = new THREE.Mesh(createLoftedBodyGeometry(headRings, 36), xrayMat);
  headMesh.name = 'silhouette-head';
  group.add(headMesh);

  // 鼻梁・両耳の控えめな立体輪郭
  const noseMesh = new THREE.Mesh(new THREE.ConeGeometry(0.012, 0.036, 10), xrayMat);
  noseMesh.position.set(0, 0.76, 0.092);
  noseMesh.rotation.x = Math.PI * 0.42;
  group.add(noseMesh);

  for (const side of [1, -1]) {
    const ear = new THREE.Mesh(new THREE.SphereGeometry(0.018, 12, 10), xrayMat);
    ear.scale.set(0.42, 1.35, 0.85);
    ear.position.set(side * 0.075, 0.772, -0.005);
    group.add(ear);
  }

  // 3. 左右上肢（肩・上腕・肘・前腕・手掌・5指 — 解剖学的正位: 手掌は+Z向き）
  for (const side of [1, -1]) {
    const armPoints = [
      [side * 0.162, 0.515, 0.005], // 肩峰・三角筋上部
      [side * 0.212, 0.440, 0.012], // 上腕近位
      [side * 0.252, 0.340, 0.016], // 上腕遠位
      [side * 0.285, 0.220, 0.018], // 肘
      [side * 0.305, 0.105, 0.020], // 前腕中央
      [side * 0.315, -0.015, 0.022], // 手関節
    ];
    const armRadii = [
      [0.044, 0.042],
      [0.038, 0.038],
      [0.035, 0.035],
      [0.031, 0.030],
      [0.030, 0.026],
      [0.026, 0.018],
    ];
    const armMesh = new THREE.Mesh(
      createTaperedTubeGeometry(armPoints, (t) => sampleStops(armRadii, t), 30, 18, true),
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
      (t) => sampleStops([[0.027, 0.015], [0.038, 0.013], [0.042, 0.012]], t),
      10,
      16,
      true
    );
    group.add(new THREE.Mesh(palmGeo, xrayMat));

    // 5本の指（肺経=母指、大腸経=示指、心包経=中指、三焦経=薬指、心・小腸経=小指）
    const digits = [
      // 母指（外側に開く）
      { pts: [[side * 0.348, -0.042, 0.026], [side * 0.372, -0.072, 0.034], [side * 0.390, -0.102, 0.040]], r: [0.011, 0.008] },
      // 示指
      { pts: [[side * 0.348, -0.092, 0.026], [side * 0.352, -0.132, 0.028], [side * 0.355, -0.172, 0.030]], r: [0.0095, 0.007] },
      // 中指
      { pts: [[side * 0.322, -0.096, 0.026], [side * 0.324, -0.145, 0.028], [side * 0.325, -0.192, 0.030]], r: [0.0098, 0.007] },
      // 薬指
      { pts: [[side * 0.296, -0.094, 0.025], [side * 0.296, -0.136, 0.027], [side * 0.295, -0.176, 0.028]], r: [0.0092, 0.0068] },
      // 小指
      { pts: [[side * 0.274, -0.088, 0.024], [side * 0.272, -0.124, 0.026], [side * 0.270, -0.156, 0.028]], r: [0.0085, 0.0062] },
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

  // 4. 左右下肢（股関節・大腿・膝・下腿・足首・足部）
  for (const side of [1, -1]) {
    const legPoints = [
      [side * 0.112, -0.035, 0.005], // 股関節
      [side * 0.116, -0.220, 0.012], // 大腿
      [side * 0.114, -0.440, 0.012], // 膝
      [side * 0.112, -0.610, 0.000], // 下腿（腓腹筋膨隆）
      [side * 0.105, -0.800, 0.005], // 足関節
      [side * 0.104, -0.855, 0.010], // 足背付け根
    ];
    const legRadii = [
      [0.068, 0.068],
      [0.062, 0.062],
      [0.048, 0.046],
      [0.046, 0.050],
      [0.032, 0.034],
      [0.034, 0.040],
    ];
    const legMesh = new THREE.Mesh(
      createTaperedTubeGeometry(legPoints, (t) => sampleStops(legRadii, t), 34, 20, true),
      xrayMat
    );
    legMesh.name = `silhouette-leg-${side > 0 ? 'L' : 'R'}`;
    group.add(legMesh);

    // 足部（踵 z=-0.05 〜 足先 z=+0.155、足底 y=-0.88）
    const footGeo = createTaperedTubeGeometry(
      [
        [side * 0.102, -0.850, -0.045], // 踵
        [side * 0.104, -0.852, 0.025],  // 土踏まず
        [side * 0.104, -0.856, 0.095],  // 中足骨部
        [side * 0.102, -0.864, 0.148],  // 足趾先端
      ],
      (t) => sampleStops([[0.026, 0.032], [0.024, 0.038], [0.019, 0.048], [0.014, 0.048]], t),
      14,
      14,
      true
    );
    group.add(new THREE.Mesh(footGeo, xrayMat));
  }

  // 5. 微妙な解剖学ガイド（正中脊椎ライン＆肋骨ケージライン）
  const spineCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0.69, -0.015),
    new THREE.Vector3(0, 0.54, -0.045),
    new THREE.Vector3(0, 0.36, -0.058),
    new THREE.Vector3(0, 0.16, -0.042),
    new THREE.Vector3(0, -0.03, -0.055),
  ]);
  const spineGeo = new THREE.TubeGeometry(spineCurve, 28, 0.0045, 8, false);
  const spineMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.16,
    depthWrite: false,
  });
  const spineMesh = new THREE.Mesh(spineGeo, spineMat);
  spineMesh.name = 'silhouette-spine-axis';
  group.add(spineMesh);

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
      baseEmissive: opts.baseEmissive ?? 0.14,
      baseOpacity: opts.baseOpacity ?? 0.72,
      luoEmissive: opts.luoEmissive ?? 0.65,
      belongEmissive: opts.belongEmissive ?? 2.05,
      targetMode: 'none',
      targetIntensity: 1.0,
      currentGlow: 0,
    });
  }

  // --------------------------------------------------------------------------
  // 1. 肺 (lungs)
  // --------------------------------------------------------------------------
  {
    const anchor = ORGAN_ANCHORS.lungs;
    const g = new THREE.Group();
    g.name = 'organ-lungs';
    const mat = makeOrganMaterial(anchor.color, { opacity: 0.56, emissiveIntensity: 0.14, depthWrite: false });

    const meshes = [];
    for (const side of [1, -1]) {
      // 左肺(+X)は心臓・心包との干渉を避けるため中〜下部を外側寄りに配置（心切痕）
      const lobePts = side > 0
        ? [
            [0.044, 0.525, 0.005],
            [0.076, 0.485, 0.008],
            [0.094, 0.435, 0.006],
            [0.096, 0.378, 0.004],
          ]
        : [
            [-0.042, 0.525, 0.005],
            [-0.068, 0.485, 0.012],
            [-0.082, 0.435, 0.014],
            [-0.086, 0.378, 0.010],
          ];
      // 左肺(+X)は心切痕のためやや細め
      const widthScale = side > 0 ? 0.82 : 1.0;
      const lobeGeo = createTaperedTubeGeometry(
        lobePts,
        (t) => {
          const r = sampleStops([[0.022, 0.024], [0.042, 0.046], [0.048, 0.056], [0.045, 0.052]], t);
          return [r[0] * widthScale, r[1]];
        },
        20,
        18,
        true
      );
      const mesh = new THREE.Mesh(lobeGeo, mat);
      g.add(mesh);
      meshes.push(mesh);
    }
    organsGroup.add(g);
    registerOrgan('lungs', g, meshes, { baseEmissive: 0.14, baseOpacity: 0.56 });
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
      // 右側（x<0, 肝臓上）をわずかに高く、肋骨弓（y≈0.29）で止まる自然なドーム高へ調整
      const domeBoost = (x < 0 ? 0.010 : 0.004) * Math.sin(Math.abs(x) * Math.PI);
      pos.setXYZ(i, x * 0.130, (y - 0.78) * 0.082 + domeBoost, z * 0.084);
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
    {
      key: 'sanjiao_upper',
      label: '上焦',
      // 胸腔シルエット（鎖骨下〜横隔膜上）の内側に収まる3段ロフト
      rings: [
        { y: -0.085, rx: 0.134, rzFront: 0.086, rzBack: 0.084, cz: -0.01 },
        { y: 0.000, rx: 0.140, rzFront: 0.092, rzBack: 0.088, cz: -0.01 },
        { y: 0.085, rx: 0.132, rzFront: 0.066, rzBack: 0.078, cz: -0.01 },
      ],
    },
    {
      key: 'sanjiao_middle',
      label: '中焦',
      // 横隔膜〜臍の腹腔シルエットに合わせた3段ロフト
      rings: [
        { y: -0.077, rx: 0.120, rzFront: 0.092, rzBack: 0.070, cz: -0.02 },
        { y: 0.000, rx: 0.124, rzFront: 0.094, rzBack: 0.072, cz: -0.02 },
        { y: 0.077, rx: 0.128, rzFront: 0.096, rzBack: 0.074, cz: -0.02 },
      ],
    },
    {
      key: 'sanjiao_lower',
      label: '下焦',
      // 臍〜骨盤腔シルエットの内側に収まる3段ロフト
      rings: [
        { y: -0.086, rx: 0.112, rzFront: 0.066, rzBack: 0.074, cz: -0.02 },
        { y: 0.000, rx: 0.130, rzFront: 0.082, rzBack: 0.076, cz: -0.02 },
        { y: 0.086, rx: 0.124, rzFront: 0.088, rzBack: 0.072, cz: -0.02 },
      ],
    },
  ];

  const evalZoneRingPoint = (ring, th) => {
    const cosT = Math.cos(th);
    const sinT = Math.sin(th);
    const rz = sinT >= 0 ? ring.rzFront : ring.rzBack;
    return new THREE.Vector3(ring.rx * cosT, ring.y, (ring.cz || 0) + rz * sinT);
  };

  for (const def of sanjiaoDefs) {
    const anchor = ORGAN_ANCHORS[def.key];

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

    // 体幹腔の輪郭に沿った半透明ロフトシェル（上下オープン・meshes[0]をシェルとして保持）
    const shellGeo = createLoftedBodyGeometry(def.rings, 36);
    const shellMesh = new THREE.Mesh(shellGeo, shellMat);
    g.add(shellMesh);

    // 上端・下端の境界リング
    const meshes = [shellMesh];
    for (const ring of [def.rings[0], def.rings[def.rings.length - 1]]) {
      const pts = [];
      const segs = 40;
      for (let i = 0; i < segs; i++) {
        const th = (i / segs) * Math.PI * 2;
        pts.push(evalZoneRingPoint(ring, th));
      }
      const loopCurve = new THREE.CatmullRomCurve3(pts, true);
      const ringMesh = new THREE.Mesh(new THREE.TubeGeometry(loopCurve, 48, 0.0028, 6, true), ringMat);
      g.add(ringMesh);
      meshes.push(ringMesh);
    }

    // 4本の縦フレームリブ（各リング断面を滑らかに結ぶ）
    for (const angleDeg of [35, 145, 215, 325]) {
      const th = THREE.MathUtils.degToRad(angleDeg);
      const ribPts = def.rings.map((ring) => evalZoneRingPoint(ring, th));
      const ribCurve = new THREE.CatmullRomCurve3(ribPts);
      const ribMesh = new THREE.Mesh(new THREE.TubeGeometry(ribCurve, 10, 0.0020, 6, false), ringMat);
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
      options.bloomStrength ?? 0.62,
      options.bloomRadius ?? 0.42,
      options.bloomThreshold ?? 0.72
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
    this.xrayMaterial.uniforms.uOpacity.value = THREE.MathUtils.lerp(0.022, 0.10, f);
    this.xrayMaterial.uniforms.uRimStrength.value = THREE.MathUtils.lerp(0.24, 0.56, f);
    this.spineMaterial.opacity = THREE.MathUtils.lerp(0.22, 0.14, f);

    // 2. 臓腑・三焦の発光アニメーション更新
    const pulse = 0.90 + 0.10 * Math.sin(elapsed * 4.2);
    for (const entry of this.organRegistry.values()) {
      let targetEmissive = entry.baseEmissive;
      let targetOpacity = entry.baseOpacity;

      if (entry.targetMode === 'belong') {
        targetEmissive = entry.belongEmissive * entry.targetIntensity * pulse;
        targetOpacity = Math.min(0.96, entry.baseOpacity + 0.24);
      } else if (entry.targetMode === 'luo') {
        targetEmissive = entry.luoEmissive * entry.targetIntensity * (0.94 + 0.06 * Math.sin(elapsed * 3.0));
        targetOpacity = Math.min(0.90, entry.baseOpacity + 0.14);
      }

      for (const mat of entry.materials) {
        if (typeof mat.emissiveIntensity === 'number') {
          mat.emissiveIntensity = THREE.MathUtils.lerp(mat.emissiveIntensity, targetEmissive, Math.min(1, dt * 8));
        }
        if (typeof mat.opacity === 'number') {
          const isShell = entry.id.startsWith('sanjiao_') && mat === entry.meshes[0]?.material;
          const desiredOp = isShell
            ? (entry.targetMode === 'none' ? 0.05 : entry.targetMode === 'belong' ? 0.18 : 0.11)
            : targetOpacity;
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
