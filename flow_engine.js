/**
 * flow_engine.js
 * Three.js 12経脈 体内流注 3Dモデル — 動的流注アニメーション・属絡表現・支脈分岐・自動カメラフォーカスエンジン
 *
 * 主な責務:
 * 1. 光の粒子移動（アクティブ経脈に沿ったヘッド光球＋残像パーティクル流注）
 * 2. 「属する」vs「絡う」の視覚的差別化
 *    - 属する (belong): 太い実線Tube＋強いBloom発光＋臓器中心への直接接続＆対象臓器の強発光
 *    - 絡う   (luo)   : 細い破線(3D破線セグメント＋外周小粒子)＋淡い発光＋対象臓器の淡発光
 *    - 三焦 (sanjiao_upper / sanjiao_middle / sanjiao_lower): 上・中・下の3エリアを進行に合わせて順次通過・発光
 * 3. 支脈分岐 (isBranch) の視覚表現（分岐ノードマーカー・分岐パルス・次経脈接続ハイライト）
 * 4. 体内流注 (internal) 通過時の人体シルエット透過度自動切替 ↔ 体表 (surface) 復帰
 * 5. カメラの滑らかな自動フォーカス（部位・前後面・四肢・セグメント長に応じた最適視点追従）
 * 6. 個別モード / 12経脈連続バトンタッチモード (肺経→大腸経→…→肝経→肺経)、速度・ステップ・シーク制御
 * 7. 経穴・部位ラベル (labelLayerGroup) の3Dビルボード表示
 */

import * as THREE from 'three';
import {
  MERIDIANS,
  ORGAN_ANCHORS,
  getMeridianById,
  getNextMeridian,
} from './meridians_data.js';

// ============================================================================
// 定数・ビジュアル設定
// ============================================================================

const TUBE_RADIUS_NORMAL = 0.0040;
const TUBE_RADIUS_BRANCH = 0.0030;
const TUBE_RADIUS_BELONG = 0.0074;

const TRAIL_PARTICLE_COUNT = 14;
const LUO_ORBIT_PARTICLE_COUNT = 10;

/**
 * ソフト発光グロー用スプライトテクスチャ（初回生成・共有キャッシュ）
 */
let sharedGlowTexture = null;

function getGlowSpriteTexture() {
  if (sharedGlowTexture) return sharedGlowTexture;
  if (typeof document === 'undefined') return null;

  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  const half = size / 2;
  const grad = ctx.createRadialGradient(half, half, 0, half, half, half);
  grad.addColorStop(0.0, 'rgba(255, 255, 255, 1.0)');
  grad.addColorStop(0.22, 'rgba(255, 255, 255, 0.85)');
  grad.addColorStop(0.55, 'rgba(255, 255, 255, 0.25)');
  grad.addColorStop(1.0, 'rgba(255, 255, 255, 0.0)');

  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  sharedGlowTexture = new THREE.CanvasTexture(canvas);
  sharedGlowTexture.colorSpace = THREE.SRGBColorSpace;
  return sharedGlowTexture;
}

/**
 * 経穴・部位ラベル用の高精細ピル型スプライトを生成
 */
function createAcupointLabelSprite(text, accentHex) {
  if (typeof document === 'undefined') return null;

  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  const dpr = 2;
  const fontSize = 22;
  ctx.font = `600 ${fontSize}px "Noto Sans JP", "Inter", sans-serif`;
  const metrics = ctx.measureText(text);
  const padX = 16;
  const padY = 10;
  const logicalW = Math.ceil(metrics.width + padX * 2);
  const logicalH = fontSize + padY * 2;

  canvas.width = logicalW * dpr;
  canvas.height = logicalH * dpr;

  ctx.scale(dpr, dpr);
  ctx.font = `600 ${fontSize}px "Noto Sans JP", "Inter", sans-serif`;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'center';

  const r = 10;
  const w = logicalW;
  const h = logicalH;

  // 背景ピル
  ctx.beginPath();
  ctx.moveTo(r, 0);
  ctx.lineTo(w - r, 0);
  ctx.quadraticCurveTo(w, 0, w, r);
  ctx.lineTo(w, h - r);
  ctx.quadraticCurveTo(w, h, w - r, h);
  ctx.lineTo(r, h);
  ctx.quadraticCurveTo(0, h, 0, h - r);
  ctx.lineTo(0, r);
  ctx.quadraticCurveTo(0, 0, r, 0);
  ctx.closePath();

  ctx.fillStyle = 'rgba(8, 14, 24, 0.84)';
  ctx.fill();

  const accentColor = new THREE.Color(accentHex);
  const cssAccent = `rgb(${Math.round(accentColor.r * 255)}, ${Math.round(accentColor.g * 255)}, ${Math.round(accentColor.b * 255)})`;
  ctx.lineWidth = 2;
  ctx.strokeStyle = cssAccent;
  ctx.stroke();

  ctx.fillStyle = '#cbd5e1';
  ctx.fillText(text, w / 2, h / 2 + 1);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.minFilter = THREE.LinearFilter;

  const material = new THREE.SpriteMaterial({
    map: texture,
    transparent: true,
    opacity: 0.88,
    depthTest: false,
    depthWrite: false,
  });

  const sprite = new THREE.Sprite(material);
  const worldScale = 0.00086;
  sprite.scale.set(logicalW * worldScale, logicalH * worldScale, 1);
  sprite.renderOrder = 20;
  return sprite;
}

/**
 * オブジェクト配下のジオメトリ・マテリアル・テクスチャを安全に破棄
 */
function disposeObjectTree(root) {
  root.traverse((obj) => {
    if (obj.geometry) {
      obj.geometry.dispose();
    }
    if (obj.material) {
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const m of mats) {
        if (m.map && m.map !== sharedGlowTexture) m.map.dispose();
        m.dispose();
      }
    }
    if (obj.isInstancedMesh && typeof obj.dispose === 'function') {
      obj.dispose();
    }
  });
}

// ============================================================================
// セグメントの幾何構築・カメラ計算ヘルパー
// ============================================================================

function buildSegmentCurve(points) {
  const vectors = points.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
  // 重複点ガード（CatmullRomCurve3 の NaN 接線対策）
  const deduped = [vectors[0]];
  for (let i = 1; i < vectors.length; i++) {
    if (vectors[i].distanceToSquared(deduped[deduped.length - 1]) > 1e-8) {
      deduped.push(vectors[i]);
    }
  }
  if (deduped.length < 2) {
    deduped.push(deduped[0].clone().add(new THREE.Vector3(0, 0.005, 0)));
  }
  return new THREE.CatmullRomCurve3(deduped, false, 'catmullrom', 0.45);
}

/**
 * 破線メッシュ用の小カプセル／ビーズ群を生成（「絡う」用）
 */
function createDashedBeadGroup(curve, color, beadRadius = 0.0022) {
  const length = Math.max(curve.getLength(), 0.02);
  const step = 0.022;
  const count = Math.max(4, Math.min(80, Math.floor(length / step)));
  const group = new THREE.Group();
  const materials = [];

  const beadGeo = new THREE.SphereGeometry(beadRadius, 8, 6);
  const mat = new THREE.MeshStandardMaterial({
    color: color.clone().lerp(new THREE.Color(0xffffff), 0.35),
    emissive: color.clone().lerp(new THREE.Color(0xffffff), 0.2),
    emissiveIntensity: 0.45,
    roughness: 0.35,
    transparent: true,
    opacity: 0.55,
    depthWrite: false,
  });
  materials.push(mat);

  const instanced = new THREE.InstancedMesh(beadGeo, mat, count);
  const dummy = new THREE.Object3D();
  const tangent = new THREE.Vector3();

  for (let i = 0; i < count; i++) {
    const t = count === 1 ? 0.5 : i / (count - 1);
    const pos = curve.getPointAt(t);
    curve.getTangentAt(t, tangent);
    dummy.position.copy(pos);
    if (tangent.lengthSq() > 1e-8) {
      dummy.lookAt(pos.clone().add(tangent));
    }
    // 進行方向にわずかに伸ばして破線ダッシュ感を出す
    dummy.scale.set(0.85, 0.85, 2.1);
    dummy.updateMatrix();
    instanced.setMatrixAt(i, dummy.matrix);
  }
  instanced.instanceMatrix.needsUpdate = true;
  group.add(instanced);

  // 補助ライン（細い破線バックボーン）
  const linePts = curve.getPoints(Math.max(16, count * 2));
  const lineGeo = new THREE.BufferGeometry().setFromPoints(linePts);
  const lineMat = new THREE.LineDashedMaterial({
    color: color.clone().lerp(new THREE.Color(0xffffff), 0.45),
    dashSize: 0.014,
    gapSize: 0.012,
    transparent: true,
    opacity: 0.45,
    depthWrite: false,
  });
  materials.push(lineMat);

  const line = new THREE.Line(lineGeo, lineMat);
  line.computeLineDistances();
  group.add(line);

  return { group, materials, instanced, line };
}

const UP_AXIS = new THREE.Vector3(0, 1, 0);

const ORGAN_ORBIT_RADII = Object.freeze({
  lungs: [0.048, 0.072, 0.052],
  kidneys: [0.028, 0.032, 0.024],
  liver: [0.074, 0.038, 0.044],
  spleen: [0.026, 0.032, 0.028],
  stomach: [0.044, 0.040, 0.034],
  large_intestine: [0.088, 0.068, 0.042],
  small_intestine: [0.062, 0.054, 0.038],
  heart: [0.044, 0.046, 0.040],
  pericardium: [0.054, 0.056, 0.048],
  bladder: [0.038, 0.032, 0.034],
  gallbladder: [0.022, 0.024, 0.022],
  eye_system: [0.018, 0.016, 0.020],
});

/**
 * 臓器キーと流注セグメントから実体中心座標（左右対臓器は leftCenter / rightCenter）を解決する
 */
function resolveOrganTarget(organKey, segment, referencePos = null) {
  const anchor = organKey ? ORGAN_ANCHORS[organKey] : null;
  if (!anchor) return null;

  let centerArr = anchor.center;
  if (Array.isArray(anchor.leftCenter) && Array.isArray(anchor.rightCenter)) {
    const lc = anchor.leftCenter;
    const rc = anchor.rightCenter;
    if (segment && Array.isArray(segment.points) && segment.points.length > 0) {
      let minLeftSq = Infinity;
      let minRightSq = Infinity;
      for (const p of segment.points) {
        const dl = (p[0] - lc[0]) ** 2 + (p[1] - lc[1]) ** 2 + (p[2] - lc[2]) ** 2;
        const dr = (p[0] - rc[0]) ** 2 + (p[1] - rc[1]) ** 2 + (p[2] - rc[2]) ** 2;
        if (dl < minLeftSq) minLeftSq = dl;
        if (dr < minRightSq) minRightSq = dr;
      }
      centerArr = minRightSq + 1e-5 < minLeftSq ? rc : lc;
    } else if (referencePos && referencePos.x < -0.015) {
      centerArr = rc;
    } else {
      centerArr = lc;
    }
  }

  return {
    anchor,
    center: centerArr ? new THREE.Vector3(...centerArr) : new THREE.Vector3(0, 0.2, 0),
  };
}

function getOrganOrbitRadii(organKey, anchor) {
  if (Array.isArray(anchor?.bounds) && anchor.bounds.length === 3) {
    return [anchor.bounds[0] * 0.51, anchor.bounds[1] * 0.34, anchor.bounds[2] * 0.51];
  }
  if (organKey && ORGAN_ORBIT_RADII[organKey]) {
    return ORGAN_ORBIT_RADII[organKey];
  }
  const r = anchor?.radius || 0.05;
  return [r * 1.06, r * 0.58, r * 1.06];
}

/**
 * セグメントの3Dバウンディング・位置特徴から最適カメラターゲットとオフセットを算出
 */
function computeSegmentCameraFocus(segment) {
  const box = new THREE.Box3();
  for (const p of segment.points) {
    box.expandByPoint(new THREE.Vector3(p[0], p[1], p[2]));
  }
  // 対象臓器が指定されている場合は臓器中心（左右対臓器は流注側）も考慮
  if (segment.targetOrgan && !Array.isArray(segment.targetOrgan)) {
    const resolved = resolveOrganTarget(segment.targetOrgan, segment);
    if (resolved?.center) {
      box.expandByPoint(resolved.center);
    }
  }

  const center = new THREE.Vector3();
  const size = new THREE.Vector3();
  box.getCenter(center);
  box.getSize(size);
  const span = Math.max(size.length(), 0.16);

  // 背面判定（膀胱経・大椎・肩甲部・肘頭後面など）
  let avgZ = 0;
  let avgX = 0;
  for (const p of segment.points) {
    avgZ += p[2];
    avgX += p[0];
  }
  avgZ /= segment.points.length;
  avgX /= segment.points.length;

  const isBackSide = avgZ < -0.018 && segment.pathType === 'surface';
  const isUpperLimb = avgX > 0.21;
  const dist = THREE.MathUtils.clamp(0.56 + span * 1.18, 0.60, 1.58);

  let offset;
  if (isBackSide) {
    offset = new THREE.Vector3(avgX > 0.08 ? 0.26 : 0.18, 0.08, -dist);
  } else if (isUpperLimb) {
    offset = new THREE.Vector3(0.32, 0.06, dist * 0.88);
  } else if (segment.pathType === 'internal') {
    offset = new THREE.Vector3(0.22, 0.06, dist * 0.92);
  } else {
    offset = new THREE.Vector3(avgX > 0.06 ? 0.24 : 0.18, 0.06, dist);
  }

  return { center, offset, span };
}

// ============================================================================
// FlowEngine クラス
// ============================================================================

export class FlowEngine {
  /**
   * @param {import('./anatomy_scene.js').AnatomyScene} anatomyScene
   * @param {object} [options]
   * @param {'individual'|'continuous'} [options.mode='individual']
   * @param {string} [options.initialMeridianId]
   * @param {number} [options.speed=1.0]
   * @param {boolean} [options.autoCamera=true]
   * @param {boolean} [options.loopIndividual=false]
   * @param {boolean} [options.bindWindowEvents=false]
   */
  constructor(anatomyScene, options = {}) {
    if (!anatomyScene) {
      throw new Error('FlowEngine: anatomyScene instance is required.');
    }

    this.anatomyScene = anatomyScene;
    this.mode = options.mode || 'individual';
    this.speed = options.speed ?? 1.0;
    this.autoCamera = options.autoCamera ?? true;
    this.loopIndividual = options.loopIndividual ?? false;
    this.isPlaying = false;
    this.disposed = false;

    this.currentMeridian = getMeridianById(options.initialMeridianId || MERIDIANS[0].id);
    this.segmentIndex = 0;
    this.segmentTime = 0;

    // ユーザーカメラ操作検出（自動追従がドラッグと競合しないように）
    this._userInteracting = false;
    this._manualOverrideCooldown = 0;
    this._lastAutoFollowTarget = new THREE.Vector3();

    // 描画コンテナ（AnatomyScene 側のグループ配下）
    this.flowGroup = new THREE.Group();
    this.flowGroup.name = 'flow-engine-meridian';
    this.anatomyScene.meridianLayerGroup.add(this.flowGroup);

    this.labelsGroup = new THREE.Group();
    this.labelsGroup.name = 'flow-engine-labels';
    this.anatomyScene.labelLayerGroup.add(this.labelsGroup);

    // 動的光粒子オブジェクト群
    this.particleGroup = new THREE.Group();
    this.particleGroup.name = 'flow-engine-particles';
    this.anatomyScene.meridianLayerGroup.add(this.particleGroup);

    // 現在の経脈セグメントランタイムデータ
    /** @type {Array<object>} */
    this.segmentVisuals = [];
    this.totalDuration = 1.0;
    this.belongConnectorGroup = null;
    this.belongCenterPulse = null;
    this.handoffPulseRing = null;

    // イベントリスナー（Task 4 UI 連携用）
    this._listeners = {
      stepChange: new Set(),
      meridianChange: new Set(),
      progress: new Set(),
      playStateChange: new Set(),
      complete: new Set(),
    };

    // OrbitControls イベント監視
    if (this.anatomyScene.controls) {
      this._onControlsStart = () => {
        this._userInteracting = true;
        this._manualOverrideCooldown = 2.2;
      };
      this._onControlsEnd = () => {
        this._userInteracting = false;
      };
      this.anatomyScene.controls.addEventListener('start', this._onControlsStart);
      this.anatomyScene.controls.addEventListener('end', this._onControlsEnd);
    }

    // 光粒子システム初期化
    this._initParticles();

    // 初期経脈ビルド
    this.loadMeridian(this.currentMeridian.id, 0, { focusCamera: false });

    // フレーム更新登録
    this._unsubscribeUpdate = this.anatomyScene.onUpdate((dt, elapsed) => {
      this.update(dt, elapsed);
    });

    if (options.bindWindowEvents) {
      this._unbindWindowEvents = this.bindWindowEvents();
    }
  }

  // --------------------------------------------------------------------------
  // パブリックイベント購読 API
  // --------------------------------------------------------------------------

  on(eventName, callback) {
    const set = this._listeners[eventName];
    if (!set) return () => {};
    set.add(callback);
    return () => set.delete(callback);
  }

  _emit(eventName, payload) {
    const set = this._listeners[eventName];
    if (!set) return;
    for (const cb of set) {
      cb(payload);
    }
  }

  // --------------------------------------------------------------------------
  // 光粒子（ヘッド球＋残像トレイル＋絡う外周小粒子）の構築
  // --------------------------------------------------------------------------

  _initParticles() {
    const glowTex = getGlowSpriteTexture();

    // 1. 先頭ヘッド光球（強Bloom）
    const headGeo = new THREE.SphereGeometry(0.0105, 16, 14);
    this.headMaterial = new THREE.MeshBasicMaterial({
      color: new THREE.Color(0xffffff),
      toneMapped: false,
    });
    this.headMesh = new THREE.Mesh(headGeo, this.headMaterial);
    this.particleGroup.add(this.headMesh);

    // 2. ヘッド周囲の加算グローハロ
    if (glowTex) {
      this.haloMaterial = new THREE.SpriteMaterial({
        map: glowTex,
        color: new THREE.Color(0x7dd3fc),
        transparent: true,
        opacity: 0.85,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        toneMapped: false,
      });
      this.haloSprite = new THREE.Sprite(this.haloMaterial);
      this.haloSprite.scale.set(0.085, 0.085, 1);
      this.particleGroup.add(this.haloSprite);
    } else {
      this.haloMaterial = null;
      this.haloSprite = null;
    }

    // 3. 残像トレイル粒子
    const trailGeo = new THREE.SphereGeometry(0.0058, 10, 8);
    this.trailParticles = [];
    for (let i = 0; i < TRAIL_PARTICLE_COUNT; i++) {
      const mat = new THREE.MeshBasicMaterial({
        color: new THREE.Color(0x7dd3fc),
        transparent: true,
        opacity: 0.7,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        toneMapped: false,
      });
      const mesh = new THREE.Mesh(trailGeo, mat);
      this.particleGroup.add(mesh);
      this.trailParticles.push({ mesh, mat, index: i });
    }

    // 4. 「絡う」時のみ臓器外周を淡く周回する小粒子群
    const luoGeo = new THREE.SphereGeometry(0.0036, 8, 6);
    this.luoOrbitParticles = [];
    for (let i = 0; i < LUO_ORBIT_PARTICLE_COUNT; i++) {
      const mat = new THREE.MeshBasicMaterial({
        color: new THREE.Color(0xfef08a),
        transparent: true,
        opacity: 0.0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(luoGeo, mat);
      mesh.visible = false;
      this.particleGroup.add(mesh);
      this.luoOrbitParticles.push({ mesh, mat, phase: (i / LUO_ORBIT_PARTICLE_COUNT) * Math.PI * 2 });
    }

    // 5. 「属する」時の臓器中心直接接続 3D 発光ビーム＆中心脈動スフィア
    this.belongConnectorGroup = new THREE.Group();
    this.belongConnectorGroup.name = 'belong-connector-beam';
    this.belongConnectorGroup.visible = false;

    this.belongConnectorOuterMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(0xffffff),
      transparent: true,
      opacity: 0.44,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      toneMapped: false,
    });
    this.belongConnectorOuterMesh = new THREE.Mesh(
      new THREE.CylinderGeometry(0.0085, 0.0062, 1, 12, 1, false),
      this.belongConnectorOuterMat
    );
    this.belongConnectorGroup.add(this.belongConnectorOuterMesh);

    this.belongConnectorCoreMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(0xffffff),
      transparent: true,
      opacity: 0.92,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      toneMapped: false,
    });
    this.belongConnectorCoreMesh = new THREE.Mesh(
      new THREE.CylinderGeometry(0.0038, 0.0028, 1, 10, 1, false),
      this.belongConnectorCoreMat
    );
    this.belongConnectorGroup.add(this.belongConnectorCoreMesh);
    this.particleGroup.add(this.belongConnectorGroup);

    this.belongCoreMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(0xffffff),
      transparent: true,
      opacity: 0.9,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      toneMapped: false,
    });
    this.belongCenterPulse = new THREE.Mesh(new THREE.SphereGeometry(0.015, 16, 12), this.belongCoreMat);
    this.belongCenterPulse.visible = false;
    this.particleGroup.add(this.belongCenterPulse);

    // 6. 次経脈接続（バトンタッチ）ハイライトリング
    this.handoffRingMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(0x38bdf8),
      transparent: true,
      opacity: 0.0,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      toneMapped: false,
    });
    this.handoffPulseRing = new THREE.Mesh(new THREE.RingGeometry(0.010, 0.018, 24), this.handoffRingMat);
    this.handoffPulseRing.visible = false;
    this.particleGroup.add(this.handoffPulseRing);
  }

  // --------------------------------------------------------------------------
  // 経脈ジオメトリ・ラベルのビルド
  // --------------------------------------------------------------------------

  /**
   * 指定経脈の流注経路・属絡差別化・支脈分岐マーカー・経穴ラベルを構築する
   * @param {string} meridianId
   * @param {number} [startSegmentIndex=0]
   * @param {object} [opts]
   */
  loadMeridian(meridianId, startSegmentIndex = 0, opts = {}) {
    const meridian = getMeridianById(meridianId);
    const prevId = this.currentMeridian?.id;
    this.currentMeridian = meridian;

    // 既存グループ破棄
    while (this.flowGroup.children.length > 0) {
      const child = this.flowGroup.children[0];
      this.flowGroup.remove(child);
      disposeObjectTree(child);
    }
    while (this.labelsGroup.children.length > 0) {
      const child = this.labelsGroup.children[0];
      this.labelsGroup.remove(child);
      disposeObjectTree(child);
    }

    this.segmentVisuals = [];
    const baseColor = new THREE.Color(meridian.hexColor || meridian.color);
    const addedLabelPositions = [];

    let accDuration = 0;

    meridian.segments.forEach((seg, idx) => {
      const curve = buildSegmentCurve(seg.points);
      const length = Math.max(curve.getLength(), 0.01);
      const duration = THREE.MathUtils.clamp(1.6 + length * 2.4, 2.0, 5.2);
      const tubularSegments = Math.max(16, Math.min(96, Math.round(length * 90)));

      const segGroup = new THREE.Group();
      segGroup.name = `segment-${seg.id}`;

      let mainMesh = null;
      let mainMat = null;
      let glowTubeMesh = null;
      let glowTubeMat = null;
      let luoVisual = null;
      let forkMarker = null;

      if (seg.relation === 'luo') {
        // 「絡う」：細い破線＋小粒子＋淡い発光
        luoVisual = createDashedBeadGroup(curve, baseColor, 0.0022);
        segGroup.add(luoVisual.group);
      } else if (seg.relation === 'belong') {
        // 「属する」：太い実線Tube＋強いBloom発光
        const tubeGeo = new THREE.TubeGeometry(curve, tubularSegments, TUBE_RADIUS_BELONG, 12, false);
        mainMat = new THREE.MeshStandardMaterial({
          color: baseColor.clone().lerp(new THREE.Color(0xffffff), 0.25),
          emissive: baseColor.clone(),
          emissiveIntensity: 1.8,
          roughness: 0.22,
          metalness: 0.05,
          transparent: true,
          opacity: 0.85,
          toneMapped: false,
        });
        mainMesh = new THREE.Mesh(tubeGeo, mainMat);
        segGroup.add(mainMesh);

        // 内側の高輝度コアTube（Bloomを確実に発火）
        const coreGeo = new THREE.TubeGeometry(curve, tubularSegments, TUBE_RADIUS_BELONG * 0.48, 8, false);
        glowTubeMat = new THREE.MeshBasicMaterial({
          color: baseColor.clone().lerp(new THREE.Color(0xffffff), 0.55).multiplyScalar(1.9),
          transparent: true,
          opacity: 0.85,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
          toneMapped: false,
        });
        glowTubeMesh = new THREE.Mesh(coreGeo, glowTubeMat);
        segGroup.add(glowTubeMesh);
      } else {
        // 通常流注（本経 or 支脈）
        const radius = seg.isBranch ? TUBE_RADIUS_BRANCH : TUBE_RADIUS_NORMAL;
        const tubeGeo = new THREE.TubeGeometry(curve, tubularSegments, radius, 10, false);
        mainMat = new THREE.MeshStandardMaterial({
          color: seg.isBranch
            ? baseColor.clone().lerp(new THREE.Color(0xfef08a), 0.25)
            : baseColor.clone(),
          emissive: baseColor.clone(),
          emissiveIntensity: 0.65,
          roughness: 0.3,
          metalness: 0.05,
          transparent: true,
          opacity: 0.4,
          depthWrite: false,
        });
        mainMesh = new THREE.Mesh(tubeGeo, mainMat);
        segGroup.add(mainMesh);
      }

      // 支脈分岐マーカー（分岐起点にリング＋発光球）
      if (seg.isBranch && seg.points.length > 0) {
        const forkGroup = new THREE.Group();
        forkGroup.position.set(...seg.points[0]);

        const forkDotMat = new THREE.MeshBasicMaterial({
          color: new THREE.Color(0xfef08a),
          transparent: true,
          opacity: 0.75,
          toneMapped: false,
        });
        const forkDot = new THREE.Mesh(new THREE.SphereGeometry(0.0062, 12, 10), forkDotMat);
        forkGroup.add(forkDot);

        const forkRingMat = new THREE.MeshBasicMaterial({
          color: baseColor.clone().lerp(new THREE.Color(0xfef08a), 0.4),
          transparent: true,
          opacity: 0.65,
          side: THREE.DoubleSide,
          depthWrite: false,
          toneMapped: false,
        });
        const forkRing = new THREE.Mesh(new THREE.RingGeometry(0.0085, 0.0125, 20), forkRingMat);
        forkGroup.add(forkRing);

        segGroup.add(forkGroup);
        forkMarker = { group: forkGroup, dotMat: forkDotMat, ring: forkRing, ringMat: forkRingMat };
      }

      this.flowGroup.add(segGroup);

      // 経穴・部位ラベル構築
      const acupointNodes = [];
      if (Array.isArray(seg.acupoints)) {
        for (const ap of seg.acupoints) {
          const apPos = new THREE.Vector3(...ap.point);
          const markerMat = new THREE.MeshBasicMaterial({
            color: baseColor.clone().lerp(new THREE.Color(0xffffff), 0.45),
            transparent: true,
            opacity: 0.85,
            toneMapped: false,
          });
          const marker = new THREE.Mesh(new THREE.SphereGeometry(0.0046, 10, 8), markerMat);
          marker.position.copy(apPos);
          this.labelsGroup.add(marker);

          // 同一座標の完全重複のみスキップし、近接ラベルは段階的オフセットで重なり回避
          const samePoint = addedLabelPositions.some((entry) => entry.anchor.distanceTo(apPos) < 0.008);
          let sprite = null;
          if (!samePoint) {
            sprite = createAcupointLabelSprite(ap.name, meridian.hexColor || meridian.color);
            if (sprite) {
              const isBackPoint = apPos.z < -0.012;
              const zOut = isBackPoint ? -0.030 : 0.024;
              const baseSideX = Math.abs(apPos.x) < 0.018 ? 0.034 : (apPos.x >= 0 ? 0.032 : -0.032);
              const candidates = [
                [baseSideX, 0.018, zOut],
                [baseSideX * 1.45, -0.022, zOut],
                [baseSideX * 1.35, 0.044, zOut],
                [-baseSideX * 1.25, 0.020, zOut],
                [baseSideX * 1.85, 0.004, zOut * 1.2],
                [-baseSideX * 1.45, -0.024, zOut * 1.2],
              ];

              let chosenPos = null;
              let bestFallbackPos = null;
              let bestMinDist = -1;

              for (const [ox, oy, oz] of candidates) {
                const cand = new THREE.Vector3(apPos.x + ox, apPos.y + oy, apPos.z + oz);
                let overlaps = false;
                let minDist = Infinity;
                for (const placed of addedLabelPositions) {
                  const dx = Math.abs(placed.spritePos.x - cand.x);
                  const dy = Math.abs(placed.spritePos.y - cand.y);
                  const dz = Math.abs(placed.spritePos.z - cand.z);
                  if (dx < 0.072 && dy < 0.028 && dz < 0.055) {
                    overlaps = true;
                  }
                  const d = placed.spritePos.distanceTo(cand);
                  if (d < minDist) minDist = d;
                }
                if (!overlaps) {
                  chosenPos = cand;
                  break;
                }
                if (minDist > bestMinDist) {
                  bestMinDist = minDist;
                  bestFallbackPos = cand;
                }
              }

              const finalPos = chosenPos || bestFallbackPos || new THREE.Vector3(apPos.x + baseSideX, apPos.y + 0.018, apPos.z + zOut);
              sprite.position.copy(finalPos);
              this.labelsGroup.add(sprite);
              addedLabelPositions.push({ anchor: apPos.clone(), spritePos: finalPos.clone() });
            }
          }
          acupointNodes.push({ marker, markerMat, sprite });
        }
      }

      this.segmentVisuals.push({
        index: idx,
        data: seg,
        curve,
        length,
        duration,
        startTime: accDuration,
        endTime: accDuration + duration,
        group: segGroup,
        mainMesh,
        mainMat,
        glowTubeMesh,
        glowTubeMat,
        luoVisual,
        forkMarker,
        acupointNodes,
      });

      accDuration += duration;
    });

    this.totalDuration = Math.max(accDuration, 0.001);

    // ヘッド／トレイルカラーを経脈カラーに同期
    this._syncParticleColors(baseColor);

    const clampedIdx = Math.max(0, Math.min(startSegmentIndex, this.segmentVisuals.length - 1));
    this.setSegment(clampedIdx, 0, {
      focusCamera: opts.focusCamera ?? true,
      immediateCamera: opts.immediateCamera ?? false,
    });

    if (prevId !== meridian.id) {
      this._emit('meridianChange', { meridian, segmentIndex: this.segmentIndex });
    }
  }

  _syncParticleColors(baseColor) {
    const brightHead = baseColor.clone().lerp(new THREE.Color(0xffffff), 0.72).multiplyScalar(2.4);
    this.headMaterial.color.copy(brightHead);
    if (this.haloMaterial) {
      this.haloMaterial.color.copy(baseColor.clone().lerp(new THREE.Color(0xffffff), 0.35));
    }
    this.trailParticles.forEach((tp, idx) => {
      const fade = 1 - idx / TRAIL_PARTICLE_COUNT;
      tp.mat.color.copy(baseColor.clone().lerp(new THREE.Color(0xffffff), 0.35 * fade));
    });
    this.belongConnectorCoreMat.color.copy(baseColor.clone().lerp(new THREE.Color(0xffffff), 0.58).multiplyScalar(2.2));
    this.belongConnectorOuterMat.color.copy(baseColor.clone().lerp(new THREE.Color(0xffffff), 0.28).multiplyScalar(1.65));
    this.belongCoreMat.color.copy(baseColor.clone().lerp(new THREE.Color(0xffffff), 0.65).multiplyScalar(2.2));
    this.handoffRingMat.color.copy(baseColor.clone().lerp(new THREE.Color(0xffffff), 0.4).multiplyScalar(1.8));
    for (const lp of this.luoOrbitParticles) {
      lp.mat.color.copy(baseColor.clone().lerp(new THREE.Color(0xffffff), 0.45));
    }
  }

  // --------------------------------------------------------------------------
  // ステップ・再生・シーク制御 API
  // --------------------------------------------------------------------------

  setMode(mode) {
    this.mode = mode === 'continuous' ? 'continuous' : 'individual';
  }

  setSpeed(speed) {
    const n = Number(speed);
    if (Number.isFinite(n) && n > 0) {
      this.speed = THREE.MathUtils.clamp(n, 0.25, 4.0);
    }
  }

  setAutoCamera(enabled) {
    this.autoCamera = Boolean(enabled);
    if (this.autoCamera && !this._userInteracting) {
      const vis = this.segmentVisuals[this.segmentIndex];
      if (vis) this._triggerCameraFocusForSegment(vis.data, false);
    }
  }

  /**
   * 手動カメラ操作／プリセット移動後に自動追従を一時停止する
   * @param {number} [cooldownSeconds=2.5]
   */
  notifyManualCameraMove(cooldownSeconds = 2.5) {
    const secs = Number(cooldownSeconds);
    if (Number.isFinite(secs) && secs >= 0) {
      this._manualOverrideCooldown = Math.max(this._manualOverrideCooldown, secs);
    }
  }

  play() {
    if (this.disposed) return;
    // 個別モードで末尾停止中なら先頭に戻して再生
    const lastVis = this.segmentVisuals[this.segmentVisuals.length - 1];
    if (
      this.mode === 'individual' &&
      lastVis &&
      this.segmentIndex === this.segmentVisuals.length - 1 &&
      this.segmentTime >= lastVis.duration - 0.01
    ) {
      this.setSegment(0, 0, { focusCamera: true });
    }
    this.isPlaying = true;
    this._emit('playStateChange', { isPlaying: true });
  }

  pause() {
    this.isPlaying = false;
    this._emit('playStateChange', { isPlaying: false });
  }

  togglePlay() {
    if (this.isPlaying) this.pause();
    else this.play();
    return this.isPlaying;
  }

  reset() {
    this.pause();
    const targetId = this.mode === 'continuous' ? MERIDIANS[0].id : this.currentMeridian.id;
    this.loadMeridian(targetId, 0, { focusCamera: true });
  }

  /**
   * 特定のセグメントと局所進行率 (0..1) へ移動
   */
  setSegment(index, localT = 0, opts = {}) {
    if (this.segmentVisuals.length === 0) return;
    const clampedIdx = Math.max(0, Math.min(index, this.segmentVisuals.length - 1));
    const prevIdx = this.segmentIndex;
    this.segmentIndex = clampedIdx;

    const vis = this.segmentVisuals[clampedIdx];
    const t = THREE.MathUtils.clamp(localT, 0, 1);
    this.segmentTime = t * vis.duration;

    this._applySegmentVisualStates(0);
    this._applyEnvironmentForSegment(vis.data, t);
    this._updateParticlesAt(vis, t, 0);

    if ((opts.focusCamera ?? true) && this.autoCamera && !this._userInteracting) {
      this._triggerCameraFocusForSegment(vis.data, opts.immediateCamera ?? false);
    }

    if (opts.emit !== false) {
      this._emit('stepChange', {
        meridian: this.currentMeridian,
        segmentIndex: this.segmentIndex,
        segment: vis.data,
        segmentChanged: prevIdx !== clampedIdx,
      });
      this._emit('progress', {
        progress: this.getProgress(),
        meridian: this.currentMeridian,
        segmentIndex: this.segmentIndex,
      });
    }
  }

  /**
   * 1ステップ前後へ移動（連続モード時は経脈をまたぐ）
   */
  stepDelta(delta) {
    const nextIdx = this.segmentIndex + delta;
    if (nextIdx >= 0 && nextIdx < this.segmentVisuals.length) {
      this.setSegment(nextIdx, 0, { focusCamera: true });
      return;
    }
    if (this.mode === 'continuous') {
      if (nextIdx >= this.segmentVisuals.length) {
        const nextM = getNextMeridian(this.currentMeridian.id);
        this.loadMeridian(nextM.id, 0, { focusCamera: true });
      } else {
        const curIdx = MERIDIANS.findIndex((m) => m.id === this.currentMeridian.id);
        const prevM = MERIDIANS[(curIdx - 1 + MERIDIANS.length) % MERIDIANS.length];
        this.loadMeridian(prevM.id, prevM.segments.length - 1, { focusCamera: true });
      }
    } else {
      this.setSegment(
        Math.max(0, Math.min(nextIdx, this.segmentVisuals.length - 1)),
        0,
        { focusCamera: true }
      );
    }
  }

  /**
   * 現在の経脈全体の進行率 [0..1] を取得
   */
  getProgress() {
    const vis = this.segmentVisuals[this.segmentIndex];
    if (!vis) return 0;
    const elapsedInMeridian = vis.startTime + this.segmentTime;
    return THREE.MathUtils.clamp(elapsedInMeridian / this.totalDuration, 0, 1);
  }

  /**
   * 経脈全体の進行率 [0..1] へシーク
   */
  setProgress(progress01) {
    if (this.segmentVisuals.length === 0) return;
    const p = THREE.MathUtils.clamp(progress01, 0, 1);
    const targetTime = p * this.totalDuration;

    let targetIdx = this.segmentVisuals.length - 1;
    for (let i = 0; i < this.segmentVisuals.length; i++) {
      if (targetTime <= this.segmentVisuals[i].endTime || i === this.segmentVisuals.length - 1) {
        targetIdx = i;
        break;
      }
    }
    const vis = this.segmentVisuals[targetIdx];
    const localT = THREE.MathUtils.clamp((targetTime - vis.startTime) / vis.duration, 0, 1);
    const changed = targetIdx !== this.segmentIndex;

    this.setSegment(targetIdx, localT, { focusCamera: changed });
  }

  // --------------------------------------------------------------------------
  // 体内／体表透過度 & 臓腑（属／絡／三焦順次発光）同期
  // --------------------------------------------------------------------------

  _applyEnvironmentForSegment(segment, localT) {
    // 1. 体内通過中は人体シルエット透明度を下げ、体表通過中は戻す
    this.anatomyScene.setSilhouetteTransparency(segment.pathType === 'internal' ? 'internal' : 'surface');

    // 2. 臓腑・三焦発光ハイライト
    this.anatomyScene.clearOrganHighlights();

    if (!segment.targetOrgan) return;

    const highlightMode =
      segment.relation === 'belong'
        ? 'belong'
        : segment.relation === 'luo'
          ? 'luo'
          : 'pass';
    const highlightIntensity =
      highlightMode === 'belong' ? 1.0 : highlightMode === 'luo' ? 0.95 : 0.85;

    if (Array.isArray(segment.targetOrgan)) {
      // 「三焦を絡う／属する」場合は上・中・下の3エリアを順に通過・発光させる
      const zones = segment.targetOrgan;
      if (zones.length === 3 && zones[0] === 'sanjiao_upper') {
        const pt = this.segmentVisuals[this.segmentIndex]?.curve.getPointAt(localT);
        const y = pt ? pt.y : 0.45;
        if (y > 0.345) {
          this.anatomyScene.highlightOrgan('sanjiao_upper', highlightMode, 1.1);
        } else if (y > 0.145) {
          this.anatomyScene.highlightOrgan('sanjiao_upper', 'luo', 0.45);
          this.anatomyScene.highlightOrgan('sanjiao_middle', highlightMode, 1.1);
        } else {
          this.anatomyScene.highlightOrgan('sanjiao_upper', 'luo', 0.40);
          this.anatomyScene.highlightOrgan('sanjiao_middle', 'luo', 0.45);
          this.anatomyScene.highlightOrgan('sanjiao_lower', highlightMode, 1.1);
        }
      } else {
        const activeZoneIdx = Math.min(
          zones.length - 1,
          Math.floor(localT * zones.length)
        );
        for (let i = 0; i <= activeZoneIdx; i++) {
          const isCurrent = i === activeZoneIdx;
          this.anatomyScene.highlightOrgan(
            zones[i],
            isCurrent ? highlightMode : 'luo',
            isCurrent ? 1.1 : 0.45
          );
        }
      }
    } else {
      this.anatomyScene.highlightOrgan(segment.targetOrgan, highlightMode, highlightIntensity);
    }
  }

  _getActiveOrganAnchorKey(segment, localT) {
    if (!segment.targetOrgan) return null;
    if (!Array.isArray(segment.targetOrgan)) return segment.targetOrgan;
    const zones = segment.targetOrgan;
    if (zones.length === 3 && zones[0] === 'sanjiao_upper') {
      const pt = this.segmentVisuals[this.segmentIndex]?.curve.getPointAt(localT);
      const y = pt ? pt.y : 0.45;
      if (y > 0.345) return 'sanjiao_upper';
      if (y > 0.145) return 'sanjiao_middle';
      return 'sanjiao_lower';
    }
    const idx = Math.min(zones.length - 1, Math.floor(localT * zones.length));
    return zones[idx];
  }

  // --------------------------------------------------------------------------
  // カメラ自動フォーカス
  // --------------------------------------------------------------------------

  _triggerCameraFocusForSegment(segment, immediate = false) {
    const { center, offset } = computeSegmentCameraFocus(segment);
    this._lastAutoFollowTarget.copy(center);
    this.anatomyScene.focusCameraOnPoint(center, offset, immediate);
  }

  // --------------------------------------------------------------------------
  // フレーム更新ループ
  // --------------------------------------------------------------------------

  update(dt, elapsed) {
    if (this.disposed || this.segmentVisuals.length === 0) return;

    if (this._manualOverrideCooldown > 0) {
      this._manualOverrideCooldown = Math.max(0, this._manualOverrideCooldown - dt);
    }

    const activeVis = this.segmentVisuals[this.segmentIndex];
    let localT = THREE.MathUtils.clamp(this.segmentTime / activeVis.duration, 0, 1);

    if (this.isPlaying) {
      this.segmentTime += dt * this.speed;

      if (this.segmentTime >= activeVis.duration) {
        // 手動操作直後のクールダウン中は自動カメラ移動を抑制
        const shouldFocus = this._manualOverrideCooldown <= 0;
        // 次ステップまたは次経脈へバトンタッチ
        if (this.segmentIndex + 1 < this.segmentVisuals.length) {
          this.setSegment(this.segmentIndex + 1, 0, { focusCamera: shouldFocus });
        } else if (this.mode === 'continuous') {
          const nextM = getNextMeridian(this.currentMeridian.id);
          this.loadMeridian(nextM.id, 0, { focusCamera: shouldFocus });
        } else if (this.loopIndividual) {
          this.setSegment(0, 0, { focusCamera: shouldFocus });
        } else {
          this.segmentTime = activeVis.duration;
          this.isPlaying = false;
          this._emit('playStateChange', { isPlaying: false });
          this._emit('complete', { meridian: this.currentMeridian });
        }
      } else {
        localT = THREE.MathUtils.clamp(this.segmentTime / activeVis.duration, 0, 1);
        // 三焦など進行中にターゲット臓器が切り替わるセグメントを連続同期
        if (Array.isArray(activeVis.data.targetOrgan)) {
          this._applyEnvironmentForSegment(activeVis.data, localT);
        }
        this._emit('progress', {
          progress: this.getProgress(),
          meridian: this.currentMeridian,
          segmentIndex: this.segmentIndex,
        });
      }
    }

    const currentVis = this.segmentVisuals[this.segmentIndex];
    const currentT = THREE.MathUtils.clamp(this.segmentTime / currentVis.duration, 0, 1);

    this._applySegmentVisualStates(elapsed);
    this._updateParticlesAt(currentVis, currentT, elapsed);

    // 長大セグメント通過中に粒子がカメラターゲットから大きく離れた場合、滑らかに追従
    if (
      this.isPlaying &&
      this.autoCamera &&
      !this._userInteracting &&
      this._manualOverrideCooldown <= 0 &&
      !this.anatomyScene.cameraAnim &&
      currentVis.length > 0.45
    ) {
      const headPos = currentVis.curve.getPointAt(currentT);
      if (headPos.distanceTo(this._lastAutoFollowTarget) > 0.28) {
        const { offset } = computeSegmentCameraFocus(currentVis.data);
        const blendedTarget = this._lastAutoFollowTarget.clone().lerp(headPos, 0.72);
        this._lastAutoFollowTarget.copy(blendedTarget);
        this.anatomyScene.focusCameraOnPoint(blendedTarget, offset, false);
      }
    }
  }

  _applySegmentVisualStates(elapsed) {
    const pulse = 0.88 + 0.12 * Math.sin(elapsed * 4.5);

    for (const vis of this.segmentVisuals) {
      const isActive = vis.index === this.segmentIndex;
      const isPassed = vis.index < this.segmentIndex;
      const isBelong = vis.data.relation === 'belong';
      const isLuo = vis.data.relation === 'luo';

      if (vis.mainMat) {
        if (isBelong) {
          vis.mainMat.emissiveIntensity = isActive ? 2.4 * pulse : isPassed ? 1.35 : 0.42;
          vis.mainMat.opacity = isActive ? 0.96 : isPassed ? 0.72 : 0.28;
        } else {
          vis.mainMat.emissiveIntensity = isActive ? 1.35 * pulse : isPassed ? 0.75 : 0.22;
          vis.mainMat.opacity = isActive ? 0.90 : isPassed ? 0.56 : 0.18;
        }
      }

      if (vis.glowTubeMat) {
        vis.glowTubeMat.opacity = isActive ? 0.90 * pulse : isPassed ? 0.45 : 0.14;
      }

      if (vis.luoVisual) {
        const beadMat = vis.luoVisual.materials[0];
        const dashMat = vis.luoVisual.materials[1];
        if (beadMat) {
          beadMat.emissiveIntensity = isActive ? 0.72 : isPassed ? 0.35 : 0.14;
          beadMat.opacity = isActive ? 0.78 : isPassed ? 0.45 : 0.18;
        }
        if (dashMat) {
          dashMat.opacity = isActive ? 0.62 : isPassed ? 0.34 : 0.15;
        }
      }

      if (vis.forkMarker) {
        const forkActive = isActive || isPassed;
        vis.forkMarker.dotMat.opacity = isActive ? 1.0 : isPassed ? 0.7 : 0.35;
        vis.forkMarker.ringMat.opacity = isActive ? 0.85 : forkActive ? 0.45 : 0.20;
        const s = isActive ? 1.0 + 0.35 * Math.sin(elapsed * 6.0) : 1.0;
        vis.forkMarker.ring.scale.setScalar(s);
        if (this.anatomyScene.camera) {
          vis.forkMarker.ring.quaternion.copy(this.anatomyScene.camera.quaternion);
        }
      }

      for (const ap of vis.acupointNodes) {
        ap.markerMat.opacity = isActive ? 1.0 : isPassed ? 0.72 : 0.32;
        if (ap.sprite) {
          ap.sprite.material.opacity = isActive ? 0.98 : isPassed ? 0.72 : 0.36;
        }
      }
    }
  }

  _updateParticlesAt(vis, localT, elapsed) {
    const curve = vis.curve;
    const headPos = curve.getPointAt(localT);
    this.headMesh.position.copy(headPos);

    // 属する時は光球とハロをより大きく輝かせる
    const isBelong = vis.data.relation === 'belong';
    const isLuo = vis.data.relation === 'luo';
    const headScale = isBelong ? 1.38 : isLuo ? 0.85 : 1.0;
    this.headMesh.scale.setScalar(headScale * (0.94 + 0.08 * Math.sin(elapsed * 7.0)));

    if (this.haloSprite && this.haloMaterial) {
      this.haloSprite.position.copy(headPos);
      const haloSize = isBelong ? 0.125 : isLuo ? 0.062 : 0.086;
      this.haloSprite.scale.set(haloSize, haloSize, 1);
      this.haloMaterial.opacity = isBelong ? 0.95 : isLuo ? 0.55 : 0.82;
    }

    // 残像トレイル粒子をヘッドの後方に配置
    const trailSpan = isLuo ? 0.32 : 0.24;
    const prevVis = this.segmentVisuals[this.segmentIndex - 1];
    const canBridgePrev = Boolean(
      prevVis &&
      !vis.data.isBranch &&
      prevVis.curve.getPointAt(1).distanceToSquared(curve.getPointAt(0)) <= 0.0025
    );
    for (let i = 0; i < this.trailParticles.length; i++) {
      const tp = this.trailParticles[i];
      const frac = (i + 1) / (this.trailParticles.length + 1);
      const sampleT = localT - frac * trailSpan;
      if (sampleT < 0) {
        // 直前セグメントと座標が連続している場合のみ末尾に自然に繋げる
        if (canBridgePrev) {
          const prevT = Math.max(0, 1 + (sampleT * vis.length) / Math.max(prevVis.length, 0.01));
          tp.mesh.visible = true;
          tp.mesh.position.copy(prevVis.curve.getPointAt(prevT));
        } else {
          tp.mesh.visible = false;
          continue;
        }
      } else {
        tp.mesh.visible = true;
        tp.mesh.position.copy(curve.getPointAt(sampleT));
      }

      const scale = (1 - frac * 0.72) * (isBelong ? 1.25 : isLuo ? 0.78 : 1.0);
      tp.mesh.scale.setScalar(scale);
      tp.mat.opacity = (1 - frac) * (isLuo ? 0.52 : 0.85);
    }

    // 「絡う」時は対象臓器・三焦エリアの外周を周回する小粒子を表示
    const activeOrganKey = this._getActiveOrganAnchorKey(vis.data, localT);
    const resolvedTarget = resolveOrganTarget(activeOrganKey, vis.data, headPos);
    const activeAnchor = resolvedTarget?.anchor || null;
    if (isLuo && resolvedTarget) {
      const center = resolvedTarget.center;
      const [rx, ry, rz] = getOrganOrbitRadii(activeOrganKey, activeAnchor);
      for (const lp of this.luoOrbitParticles) {
        lp.mesh.visible = true;
        const ang = elapsed * 1.8 + lp.phase;
        const elev = Math.sin(ang * 1.5 + lp.phase) * ry;
        lp.mesh.position.set(
          center.x + Math.cos(ang) * rx,
          center.y + elev,
          center.z + Math.sin(ang) * rz
        );
        lp.mat.opacity = 0.45 + 0.25 * Math.sin(elapsed * 4 + lp.phase);
      }
    } else {
      for (const lp of this.luoOrbitParticles) {
        lp.mesh.visible = false;
      }
    }

    // 「属する」時は対象臓器の中心への直接3D発光ビーム＋中心パルスを表示
    if (isBelong && resolvedTarget?.center) {
      const organCenter = resolvedTarget.center;
      this.belongCenterPulse.visible = true;
      this.belongCenterPulse.position.copy(organCenter);
      this.belongCenterPulse.scale.setScalar(0.85 + 0.35 * Math.sin(elapsed * 5.2));

      const beamDir = this._tmpBelongDir || (this._tmpBelongDir = new THREE.Vector3());
      const beamMid = this._tmpBelongMid || (this._tmpBelongMid = new THREE.Vector3());
      beamDir.subVectors(organCenter, headPos);
      const distToCenter = beamDir.length();
      if (distToCenter > 0.008 && distToCenter < 0.38) {
        beamMid.addVectors(headPos, organCenter).multiplyScalar(0.5);
        this.belongConnectorGroup.position.copy(beamMid);
        beamDir.divideScalar(distToCenter);
        this.belongConnectorGroup.quaternion.setFromUnitVectors(UP_AXIS, beamDir);
        this.belongConnectorGroup.scale.set(1, distToCenter, 1);
        const beamPulse = 0.85 + 0.15 * Math.sin(elapsed * 6.0);
        this.belongConnectorCoreMat.opacity = 0.92 * beamPulse;
        this.belongConnectorOuterMat.opacity = 0.46 * beamPulse;
        this.belongConnectorGroup.visible = true;
      } else {
        this.belongConnectorGroup.visible = false;
      }
    } else {
      this.belongCenterPulse.visible = false;
      this.belongConnectorGroup.visible = false;
    }

    // 次経脈への接続終点バトンタッチリング
    if (vis.data.connectsToNext && vis.data.points.length > 0) {
      const endPt = vis.data.points[vis.data.points.length - 1];
      this.handoffPulseRing.visible = true;
      this.handoffPulseRing.position.set(endPt[0], endPt[1], endPt[2]);
      const ringScale = 0.9 + 0.45 * ((elapsed * 1.4) % 1);
      this.handoffPulseRing.scale.setScalar(ringScale);
      this.handoffRingMat.opacity = 0.85 * (1 - ((elapsed * 1.4) % 1));
      if (this.anatomyScene.camera) {
        this.handoffPulseRing.quaternion.copy(this.anatomyScene.camera.quaternion);
      }
    } else {
      this.handoffPulseRing.visible = false;
    }
  }

  // --------------------------------------------------------------------------
  // index.html の CustomEvent ブリッジとの自動接続ヘルパー（Task 4 用）
  // --------------------------------------------------------------------------

  bindWindowEvents() {
    if (typeof window === 'undefined') return () => {};

    const handlers = {
      'meridian:stateChange': (e) => {
        const detail = e.detail || {};
        if (detail.mode) this.setMode(detail.mode);
        if (typeof detail.speed === 'number') this.setSpeed(detail.speed);
        if (typeof detail.autoCamera === 'boolean') this.setAutoCamera(detail.autoCamera);

        if (detail.meridianId && detail.meridianId !== this.currentMeridian.id) {
          this.loadMeridian(detail.meridianId, detail.segmentIndex || 0, { focusCamera: true });
        } else if (typeof detail.segmentIndex === 'number' && detail.segmentIndex !== this.segmentIndex) {
          this.setSegment(detail.segmentIndex, 0, { focusCamera: true });
        }
      },
      'meridian:modeChange': (e) => {
        if (e.detail?.mode) this.setMode(e.detail.mode);
      },
      'meridian:playToggle': (e) => {
        if (e.detail?.isPlaying) this.play();
        else this.pause();
      },
      'meridian:reset': () => {
        this.reset();
      },
      'meridian:scrub': (e) => {
        if (typeof e.detail?.progress === 'number') {
          this.setProgress(e.detail.progress);
        }
      },
      'meridian:speedChange': (e) => {
        if (typeof e.detail?.speed === 'number') {
          this.setSpeed(e.detail.speed);
        }
      },
      'meridian:autoCameraChange': (e) => {
        if (typeof e.detail?.autoCamera === 'boolean') {
          this.setAutoCamera(e.detail.autoCamera);
        }
      },
      'meridian:cameraPreset': (e) => {
        if (e.detail) {
          this._manualOverrideCooldown = 2.0;
          this.anatomyScene.focusCameraPreset(e.detail);
        }
      },
      'meridian:layerChange': (e) => {
        if (e.detail?.layers) {
          this.anatomyScene.setLayerVisibility(e.detail.layers);
        }
      },
    };

    for (const [evt, fn] of Object.entries(handlers)) {
      window.addEventListener(evt, fn);
    }

    return () => {
      for (const [evt, fn] of Object.entries(handlers)) {
        window.removeEventListener(evt, fn);
      }
    };
  }

  // --------------------------------------------------------------------------
  // クリーンアップ
  // --------------------------------------------------------------------------

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.isPlaying = false;

    if (this._unsubscribeUpdate) {
      this._unsubscribeUpdate();
      this._unsubscribeUpdate = null;
    }
    if (this._unbindWindowEvents) {
      this._unbindWindowEvents();
      this._unbindWindowEvents = null;
    }
    if (this.anatomyScene.controls) {
      this.anatomyScene.controls.removeEventListener('start', this._onControlsStart);
      this.anatomyScene.controls.removeEventListener('end', this._onControlsEnd);
    }

    disposeObjectTree(this.flowGroup);
    disposeObjectTree(this.labelsGroup);
    disposeObjectTree(this.particleGroup);

    this.anatomyScene.meridianLayerGroup.remove(this.flowGroup);
    this.anatomyScene.meridianLayerGroup.remove(this.particleGroup);
    this.anatomyScene.labelLayerGroup.remove(this.labelsGroup);

    for (const set of Object.values(this._listeners)) {
      set.clear();
    }
  }
}

/**
 * ファクトリ関数
 * @param {import('./anatomy_scene.js').AnatomyScene} anatomyScene
 * @param {object} [options]
 * @returns {FlowEngine}
 */
export function createFlowEngine(anatomyScene, options = {}) {
  return new FlowEngine(anatomyScene, options);
}
