'use strict';
/* =============================================================
 * GazeFollow 跨端实时演示 —— 前端逻辑
 *  电脑端(role=pc)   : 收手机 WebRTC 流(左栏) + 发帧给本地推理服务
 *                      + 收结果帧(右栏) + ROI 标注 + 实时分数/排名
 *                      + 实时得分曲线/导出 + 热力图例 + 就绪管理
 *  手机端(role=phone): getUserMedia 摄像头 -> WebRTC 推流到电脑
 * 二进制帧协议见 server.py 头部注释（F1 上行 / F2 下行）
 * ============================================================= */

const qs = new URLSearchParams(location.search);
const IS_PHONE = qs.get('role') === 'phone'; // 仅手机扫码带 role=phone 时进拍视频页，其余一律进电脑端
let ROOM = (qs.get('room') || '').trim();
const WS_BASE = (location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host;

const $ = (id) => document.getElementById(id);
const pcView = $('pc-view'), phoneView = $('phone-view');

/* ---------------- 通用 ---------------- */
function showView(v) {
  pcView.classList.add('hidden');
  phoneView.classList.add('hidden');
  $(v).classList.remove('hidden');
}
showView(IS_PHONE ? 'phone-view' : 'pc-view');

let toastTimer = null;
function flash(text) {
  const t = $('toast');
  t.textContent = text;
  t.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.add('hidden'), 3200);
}

function makeRoom() {
  return Math.random().toString(36).slice(2, 8).toUpperCase();
}

function esc(s) {
  const d = document.createElement('div');
  d.textContent = String(s);
  return d.innerHTML;
}

function formatEp(raw) {
  if (!raw) return { label: 'CUDA', cls: '' };
  const s = String(raw);
  const low = s.toLowerCase();
  if (low.includes('tensorrt')) return { label: 'TensorRT', cls: '' };
  if (low.includes('cuda')) return { label: 'CUDA', cls: '' };
  if (low.includes('cpu')) return { label: 'CPU', cls: 'ep-cpu' };
  return { label: s.toUpperCase().slice(0, 12), cls: '' };
}

function timeStampTag() {
  const d = new Date();
  const pad = (n) => String(n).padStart(2, '0');
  return d.getFullYear() + pad(d.getMonth() + 1) + pad(d.getDate()) + '_' +
    pad(d.getHours()) + pad(d.getMinutes()) + pad(d.getSeconds());
}

/* =============================================================
 * 电脑端
 * ============================================================= */
let sig = null, sigTimer = null;      // 信令 WebSocket
let ses = null, sesTimer = null;      // 帧会话 WebSocket
let pc = null;                        // RTCPeerConnection（接收端）
let remoteStream = null;              // 手机推来的流
let ROIS = {};                        // {name: {box:[x1,y1,x2,y2]}} 归一化
let roiVisible = {};                  // {name: bool} 物体当前是否在画面内
let marking = false, markStart = null, markCur = null, pendingBox = null;
let frameSeq = 0, sending = false;
let resultTimes = [];                 // 结果到达时间（算 fps）
const capCanvas = document.createElement('canvas');
const capCtx = capCanvas.getContext('2d');

// 就绪状态 & 后端信息
let pipeState = 'connecting';         // 'connecting' | 'loading' | 'ready' | 'error'
let currentEpRaw = 'cuda';
let hasFirstResult = false;
let currentRightMode = 'mix';

// 得分 UI 节流 & 稳定滚动状态
let currentScoreMode = null;          // null | 'classroom' | 'museum'
let lastRankDomMs = 0;

// 实时得分曲线历史数据
const MAX_HISTORY = 36000;            // 25fps 约 24 分钟完整明细
let scoreHistory = [];
let historyStartMs = 0;
let lastHistoryNFrames = 0;
let lastHistoryMode = null;
let lastHistoryKeysSig = '';
let lastChartDrawMs = 0;
let chartCollapsed = false;

// 左右两栏严格同帧同步状态（按 frame_id 对齐左栏原图与右栏结果图）
let syncFramesEnabled = true;
const MAX_SYNC_CACHE = 32;
const sentFrameCache = new Map();     // frameId (Number) -> JPEG Blob
let lastSyncedLeftImg = null;
let lastRenderedRightImg = null;
let syncRenderToken = 0;              // 防止异步解码乱序覆盖新帧

let currentPhoneUrl = '';

if (!IS_PHONE) initPC();

function updatePhoneQr(originBase) {
  const base = (originBase || location.origin).replace(/\/+$/, '');
  const phoneUrl = base + '/?role=phone&room=' + encodeURIComponent(ROOM);
  if (phoneUrl === currentPhoneUrl) return;
  currentPhoneUrl = phoneUrl;
  $('room-url').textContent = phoneUrl;
  $('qr').src = '/qr.png?url=' + encodeURIComponent(phoneUrl);
}

function initPC() {
  // Bug 1 修复：首次自动生成房号后写回 URL，刷新不换房号、不丢 ROI、手机无需重扫
  if (!ROOM) {
    ROOM = makeRoom();
    try {
      const u = new URL(location.href);
      u.searchParams.delete('role');
      u.searchParams.set('room', ROOM);
      history.replaceState(null, '', u.pathname + u.search + u.hash);
    } catch (e) { /* ignore */ }
  }
  $('st-room').textContent = '房间 ' + ROOM;
  updatePhoneQr(location.origin);
  $('btn-copy').onclick = async () => {
    try { await navigator.clipboard.writeText(currentPhoneUrl); flash('手机链接已复制'); }
    catch (e) { window.prompt('复制此链接到手机浏览器打开：', currentPhoneUrl); }
  };
  try {
    const saved = JSON.parse(localStorage.getItem('gf_rois_' + ROOM) || '{}');
    if (saved && typeof saved === 'object') ROIS = saved;
  } catch (e) { /* ignore */ }

  renderRoiList();
  setPipeState('connecting', '正在连接本地推理服务…');
  updateHeatLegend(currentRightMode);
  ensurePeerConnection();
  connectSignal();
  connectSession();
  setupControls();
  setupChartControls();
  setupMarking();
  startCaptureLoop();
  drawScoreChart();
  window.addEventListener('resize', () => {
    drawRoiOverlay();
    drawScoreChart();
    if (syncFramesEnabled && lastSyncedLeftImg) drawLeftSync(lastSyncedLeftImg);
    if (lastRenderedRightImg) drawRight(lastRenderedRightImg);
  });
  setInterval(() => { drawRoiOverlay(); }, 40);   // 双保险：无新帧时也刷新 ROI
}

/* ---------------- 推理引擎就绪状态管理 ---------------- */
function updateEpTag(rawEp, isError) {
  if (rawEp) currentEpRaw = rawEp;
  const el = $('tb-ep');
  if (!el) return;
  const info = formatEp(currentEpRaw);
  el.textContent = info.label;
  el.title = '推理后端：' + currentEpRaw;
  el.classList.remove('ep-cpu', 'ep-err');
  if (isError) el.classList.add('ep-err');
  else if (info.cls) el.classList.add(info.cls);
}

function setPipeState(state, detailMsg) {
  const prevState = pipeState;
  pipeState = state;
  const isReady = state === 'ready';

  // 1) 右侧控制栏状态条
  const banner = $('pipe-banner');
  const bText = $('pipe-banner-text');
  const prog = $('pipe-progress');
  if (banner && bText && prog) {
    banner.classList.remove('loading', 'ready', 'error');
    if (state === 'ready') {
      banner.classList.add('ready');
      prog.classList.add('hidden');
      bText.textContent = detailMsg || ('推理引擎就绪 · ' + formatEp(currentEpRaw).label);
    } else if (state === 'error') {
      banner.classList.add('error');
      prog.classList.add('hidden');
      bText.textContent = detailMsg || '推理模型加载失败';
    } else {
      banner.classList.add('loading');
      prog.classList.remove('hidden');
      bText.textContent = detailMsg || (state === 'connecting' ? '正在连接推理服务…' : '模型加载中，请稍候…');
    }
  }

  // 2) 右栏标题标签
  const lbl = $('pipe-label');
  if (lbl) {
    lbl.classList.remove('tag-warn', 'tag-err');
    if (state === 'ready') {
      lbl.textContent = '已就绪 · ' + formatEp(currentEpRaw).label;
    } else if (state === 'error') {
      lbl.textContent = '模型加载失败';
      lbl.classList.add('tag-err');
    } else if (state === 'connecting') {
      lbl.textContent = '连接推理服务中…';
      lbl.classList.add('tag-warn');
    } else {
      lbl.textContent = '模型加载中…';
      lbl.classList.add('tag-warn');
    }
  }

  // 3) 依赖后端推理就绪的控件禁用/启用
  const needReadyIds = [
    'mode-select', 'btn-apply-roi', 'btn-reset-scores',
    'btn-reset-heat', 'btn-reseg', 'chk-seg-mask',
  ];
  for (const id of needReadyIds) {
    const el = $(id);
    if (!el) continue;
    el.disabled = !isReady;
    if (el.tagName !== 'INPUT') {
      el.title = isReady ? '' : (state === 'error' ? '推理模型加载失败，当前不可用' : '请等待推理模型加载就绪');
    }
  }

  // 4) 右栏占位区同步状态
  const ph = $('right-placeholder');
  const phText = $('right-placeholder-text');
  const spinner = $('right-spinner');
  if (ph && phText && spinner && !hasFirstResult) {
    ph.classList.remove('hidden');
    ph.classList.toggle('is-error', state === 'error');
    spinner.classList.toggle('hidden', state === 'ready' || state === 'error');
    if (state === 'ready') {
      phText.textContent = '模型已就绪，等待视频画面输入…';
    } else if (state === 'error') {
      phText.textContent = detailMsg || '推理模型加载失败，请检查后端终端输出';
    } else if (state === 'connecting') {
      phText.textContent = '正在连接本地推理服务…';
    } else {
      phText.textContent = '模型加载中（DEIMv2 + Gazelle ONNX），请稍候…';
    }
  }

  // 5) EP 徽章
  updateEpTag(currentEpRaw, state === 'error');

  // 6) 若从非就绪切到就绪，且本地已有 ROI，自动同步给服务端
  if (isReady && prevState !== 'ready' && Object.keys(ROIS).length) {
    sendCtrl({ type: 'roi', rois: ROIS });
  }
}

/* ---------------- 热力图图例联动 ---------------- */
function updateHeatLegend(mode) {
  currentRightMode = mode || 'mix';
  const el = $('heat-legend');
  if (!el) return;
  const hasHeat = currentRightMode === 'mix' || currentRightMode === 'overlay';
  el.classList.toggle('hidden', !hasHeat);
}

/* ---------------- 检测人数显示 ---------------- */
function updateHeadsDisplay(nHeads) {
  const el = $('tb-heads');
  if (el) el.textContent = '人数 ' + (Number(nHeads) || 0);
}

/* ---------------- 信令（房间配对 + WebRTC 中继） ---------------- */
function connectSignal() {
  clearTimeout(sigTimer);
  try { sig && sig.close(); } catch (e) { /* ignore */ }
  sig = new WebSocket(WS_BASE + '/ws?role=pc&room=' + encodeURIComponent(ROOM));
  sig.onopen = () => setConn(true);
  sig.onclose = () => { setConn(false); sigTimer = setTimeout(connectSignal, 2000); };
  sig.onerror = () => { /* onclose 会兜底重连 */ };
  sig.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === 'status') flash(m.text);
    else if (m.type === 'peer') {
      if (m.event === 'joined') flash('手机已接入，正在建立视频通道…');
      else if (m.event === 'left') flash('手机已断开');
    } else if (m.type === 'relay') {
      onRemoteSignal(m.data);
    }
  };
}

function setConn(ok) {
  const el = $('st-conn');
  el.textContent = ok ? '信令已连接' : '信令断线重连中…';
  el.classList.toggle('ok', ok);
}

function ensurePeerConnection() {
  if (pc) return;
  pc = new RTCPeerConnection({
    iceServers: [{ urls: 'stun:stun.l.google.com:19302' }],   // 局域网内直连，STUN 仅兜底
  });
  pc.ontrack = (ev) => {
    remoteStream = ev.streams[0];
    if (srcMode() === 'phone') {
      const v = $('left-video');
      v.src = '';
      v.srcObject = remoteStream;
      v.play().catch(() => {});
      $('src-label').textContent = '手机直播';
    }
    $('left-placeholder').classList.add('hidden');
    flash('已收到手机视频流');
  };
  pc.onicecandidate = (ev) => {
    if (ev.candidate && sig && sig.readyState === 1) {
      sig.send(JSON.stringify({ type: 'relay', data: { kind: 'ice', candidate: ev.candidate } }));
    }
  };
  pc.onconnectionstatechange = () => {
    if (pc.connectionState === 'failed') flash('WebRTC 连接失败，稍后自动重试');
  };
}

async function onRemoteSignal(d) {
  if (!pc) return;
  try {
    if (d.kind === 'offer') {
      await pc.setRemoteDescription({ type: 'offer', sdp: d.sdp });
      const ans = await pc.createAnswer();
      await pc.setLocalDescription(ans);
      if (sig && sig.readyState === 1) {
        sig.send(JSON.stringify({ type: 'relay', data: { kind: 'answer', sdp: ans.sdp } }));
      }
    } else if (d.kind === 'ice' && d.candidate) {
      await pc.addIceCandidate(d.candidate);
    }
  } catch (e) { console.warn('信令处理失败', e); }
}

/* ---------------- 帧会话（<-> 本地推理服务） ---------------- */
function connectSession() {
  clearTimeout(sesTimer);
  try { ses && ses.close(); } catch (e) { /* ignore */ }
  setPipeState('connecting', '正在连接本地推理服务…');
  ses = new WebSocket(WS_BASE + '/session?room=' + encodeURIComponent(ROOM));
  ses.binaryType = 'arraybuffer';
  ses.onopen = () => {
    flash('推理会话已连接');
  };
  ses.onclose = () => {
    clearSyncFrames();
    setPipeState('connecting', '推理会话断线，2 秒后重连…');
    sesTimer = setTimeout(connectSession, 2000);
  };
  ses.onmessage = (ev) => {
    if (typeof ev.data === 'string') {
      const m = JSON.parse(ev.data);
      if (m.type === 'hello') {
        if (m.server_origin) updatePhoneQr(m.server_origin);
        if (m.ep) currentEpRaw = m.ep;
        if (m.right_mode) {
          $('mode-select').value = m.right_mode;
          updateHeatLegend(m.right_mode);
        }
        updateSegUi(m);
        // 若本地无 ROI 但后端已有（例如其他窗口配置过），同步过来
        if (!Object.keys(ROIS).length && m.rois && Object.keys(m.rois).length) {
          ROIS = m.rois;
          renderRoiList();
          localStorage.setItem('gf_rois_' + ROOM, JSON.stringify(ROIS));
        }
        if (m.ready) {
          setPipeState('ready', '推理引擎就绪 · ' + formatEp(currentEpRaw).label);
        } else if (m.failed) {
          setPipeState('error', m.ready_msg || '推理模型加载失败');
        } else {
          setPipeState('loading', '模型加载中（DEIMv2 + Gazelle ONNX）…');
        }
      } else if (m.type === 'status') {
        if (m.text) flash(m.text);
        if (m.ep) currentEpRaw = m.ep;
        updateSegUi(m);
        if (m.ready === true) {
          setPipeState('ready', '推理引擎就绪 · ' + formatEp(currentEpRaw).label);
        } else if (m.failed === true || (m.ready === false && m.text && m.text.includes('失败'))) {
          setPipeState('error', m.text || '推理模型加载失败');
        }
        if ('rois' in m && !Object.keys(m.rois || {}).length) {
          clearScoreHistory();
          renderScores({ mode: null });
        }
      } else if (m.type === 'scores') {
        if (pipeState !== 'ready') {
          setPipeState('ready', '推理引擎就绪 · ' + formatEp(currentEpRaw).label);
        }
        if (m.right_mode && m.right_mode !== currentRightMode) {
          updateHeatLegend(m.right_mode);
        }
        if (m.seg_backend || m.roi_visible) updateSegUi(m);
        recordScoreSample(m);
        renderScores(m);
      } else if (m.type === 'error') {
        flash(m.msg);
      }
      return;
    }
    // ---- 二进制结果帧：F2 + frame_id + sent_ts + proc_ms + JPEG ----
    if (ev.data.byteLength < 27) return;
    const dv = new DataView(ev.data, 0, 26);
    if (String.fromCharCode(dv.getUint8(0), dv.getUint8(1)) !== 'F2') return;
    if (pipeState !== 'ready') {
      setPipeState('ready', '推理引擎就绪 · ' + formatEp(currentEpRaw).label);
    }
    hasFirstResult = true;
    const sentTs = dv.getFloat64(10);
    const procMs = dv.getFloat64(18);
    const now = performance.now();
    $('st-latency').textContent = '端到端 ' + Math.round(now - sentTs) + ' ms';
    $('st-proc').textContent = '推理 ' + Math.round(procMs) + ' ms';
    resultTimes.push(now);
    if (resultTimes.length > 12) resultTimes.shift();
    if (resultTimes.length >= 2) {
      const dt = (resultTimes[resultTimes.length - 1] - resultTimes[0]) / (resultTimes.length - 1);
      $('st-fps').textContent = (dt > 0 ? (1000 / dt) : 0).toFixed(1) + ' fps';
    }
    const fid = Number(dv.getBigUint64(2));
    $('st-frames').textContent = '已处理帧 #' + fid;
    const rightBlob = new Blob([ev.data.slice(26)], { type: 'image/jpeg' });
    const leftBlob = syncFramesEnabled ? takeCachedFrame(fid) : null;
    $('right-placeholder').classList.add('hidden');
    renderSyncedPair(leftBlob, rightBlob);
  };
}

function sendCtrl(obj) {
  if (ses && ses.readyState === 1) ses.send(JSON.stringify(obj));
  else flash('推理服务未连接，稍后再试');
}

function cacheSentFrame(fid, blob) {
  if (!syncFramesEnabled) return;
  sentFrameCache.set(fid, blob);
  while (sentFrameCache.size > MAX_SYNC_CACHE) {
    const oldestKey = sentFrameCache.keys().next().value;
    sentFrameCache.delete(oldestKey);
  }
}

function takeCachedFrame(fid) {
  const matched = sentFrameCache.get(fid) || null;
  for (const k of sentFrameCache.keys()) {
    if (k <= fid) sentFrameCache.delete(k);
    else break;
  }
  return matched;
}

function releaseBitmap(img) {
  if (img && typeof img.close === 'function') {
    try { img.close(); } catch (e) { /* ignore */ }
  }
}

function clearSyncFrames() {
  sentFrameCache.clear();
  releaseBitmap(lastSyncedLeftImg);
  lastSyncedLeftImg = null;
  const sc = $('left-sync-canvas');
  if (sc) sc.classList.add('hidden');
}

function decodeBlob(blob) {
  if (!blob) return Promise.resolve(null);
  if (window.createImageBitmap) {
    return createImageBitmap(blob).catch(() => null);
  }
  return new Promise((resolve) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
    img.onerror = () => { URL.revokeObjectURL(url); resolve(null); };
    img.src = url;
  });
}

function renderSyncedPair(leftBlob, rightBlob) {
  const token = ++syncRenderToken;
  Promise.all([decodeBlob(leftBlob), decodeBlob(rightBlob)]).then(([leftImg, rightImg]) => {
    if (token !== syncRenderToken) {
      releaseBitmap(leftImg);
      releaseBitmap(rightImg);
      return;
    }
    // 左右在同一帧周期内同步刷新，实现严格同帧对齐
    if (syncFramesEnabled && leftImg) {
      drawLeftSync(leftImg);
      releaseBitmap(lastSyncedLeftImg);
      lastSyncedLeftImg = leftImg;
      $('left-sync-canvas').classList.remove('hidden');
    } else if (leftImg) {
      releaseBitmap(leftImg);
    }
    if (rightImg) {
      drawRight(rightImg);
      releaseBitmap(lastRenderedRightImg);
      lastRenderedRightImg = rightImg;
    }
  });
}

function drawImageFit(box, cv, img) {
  const cw = box.clientWidth, ch = box.clientHeight;
  if (!cw || !ch || !img) return;
  if (cv.width !== cw || cv.height !== ch) { cv.width = cw; cv.height = ch; }
  const iw = img.width || img.naturalWidth, ih = img.height || img.naturalHeight;
  if (!iw || !ih) return;
  const s = Math.min(cw / iw, ch / ih);
  const w = iw * s, h = ih * s, x = (cw - w) / 2, y = (ch - h) / 2;
  const ctx = cv.getContext('2d');
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, cw, ch);
  ctx.drawImage(img, x, y, w, h);
}

function drawLeftSync(img) {
  drawImageFit($('left-box'), $('left-sync-canvas'), img);
}

function drawRight(img) {
  drawImageFit($('right-box'), $('right-canvas'), img);
}

/* ---------------- 分割与物体在画状态 UI 同步 ---------------- */
function updateSegUi(m) {
  if ('enable_seg' in m && $('chk-seg-mask')) {
    $('chk-seg-mask').checked = !!m.enable_seg;
  }
  if (m.seg_backend && $('seg-engine-hint')) {
    $('seg-engine-hint').textContent = m.seg_backend === 'off'
      ? '跟踪分割：已关闭'
      : ('跟踪分割：' + m.seg_backend);
  }
  if (m.roi_visible && typeof m.roi_visible === 'object') {
    let changed = false;
    for (const k of Object.keys(ROIS)) {
      const nextVal = k in m.roi_visible ? !!m.roi_visible[k] : undefined;
      if (roiVisible[k] !== nextVal) {
        roiVisible[k] = nextVal;
        changed = true;
      }
    }
    if (changed) renderRoiList();
  }
}

/* ---------------- 分数 / 排名（顶栏 + 底部右侧排行，无闪烁 & 保留滚动） ---------------- */
function setScoreViewMode(mode) {
  const emptyEl = $('score-empty');
  const clsEl = $('score-classroom');
  const musEl = $('score-museum');
  const rankPane = $('chart-rank-pane');
  emptyEl.classList.toggle('hidden', !!mode);
  clsEl.classList.toggle('hidden', mode !== 'classroom');
  musEl.classList.toggle('hidden', mode !== 'museum');
  if (rankPane) {
    const showSideRank = mode === 'museum';
    rankPane.classList.toggle('hidden', !showSideRank);
    // 左右分栏变化后，在下一帧按新宽度重绘折线画布
    requestAnimationFrame(() => drawScoreChart());
  }
}

function renderScores(m) {
  const mode = m.mode || null;
  const modeChanged = mode !== currentScoreMode;
  if (modeChanged) {
    currentScoreMode = mode;
    setScoreViewMode(mode);
    lastRankDomMs = 0; // 模式切换后立刻刷新表格
  }

  // 1) 右上角指标（Bug 3 修复：永不覆写 topbar-right.innerHTML，只更新独立 span）
  if (m.ms_ema != null) {
    $('tb-ms').textContent = ((m.ms_ema || 0) | 0) + ' ms/帧';
  }
  if (m.n_heads != null) {
    updateHeadsDisplay(m.n_heads);
  }

  // 2) 左上角模式内容 + 底部右侧排行榜（纯 textContent 原地更新，不销毁滚动容器）
  if (mode === 'classroom') {
    const name = (Object.keys(m.realtime || {})[0]) || '焦点区';
    const rt = Number((m.realtime || {})[name] || 0);
    const avg = m.class_score != null ? Number(m.class_score) : 0;
    $('cls-rt').textContent = rt.toFixed(4);
    $('cls-name').textContent = name;
    $('cls-avg').textContent = avg.toFixed(4);
    $('cls-frames').textContent = String(m.n_frames || 0);
  } else if (mode === 'museum') {
    const now = performance.now();
    // 节流至 ~5Hz，减少视觉抖动并让滚轮滚动极其顺滑；首次/重置/切换模式立即刷新
    if (modeChanged || (m.n_frames || 0) <= 1 || now - lastRankDomMs >= 200) {
      lastRankDomMs = now;
      updateRankTable(m.ranking || [], m.realtime || {});
      updateBottomRankPane(m.ranking || [], m.average || {});
    }
  }
}

function updateBottomRankPane(ranking, averageMap) {
  const tbody = $('chart-rank-tbody');
  if (!tbody) return;
  const rows = tbody.rows;
  const names = ranking.map((r) => r[0]);

  while (rows.length < ranking.length) {
    const tr = document.createElement('tr');
    const tdLeft = document.createElement('td');
    const wrap = document.createElement('span');
    wrap.className = 'cr-name';
    const idxEl = document.createElement('span');
    idxEl.className = 'cr-idx';
    const dotEl = document.createElement('span');
    dotEl.className = 'cr-dot';
    const nameEl = document.createElement('span');
    wrap.appendChild(idxEl);
    wrap.appendChild(dotEl);
    wrap.appendChild(nameEl);
    tdLeft.appendChild(wrap);

    const tdRight = document.createElement('td');
    tr.appendChild(tdLeft);
    tr.appendChild(tdRight);
    tbody.appendChild(tr);
  }
  while (rows.length > ranking.length) {
    tbody.removeChild(tbody.lastChild);
  }

  for (let i = 0; i < ranking.length; i++) {
    const [name, normVal] = ranking[i];
    const avgVal = averageMap && averageMap[name] != null ? Number(averageMap[name]) : null;
    const col = roiColorForName(name, names);
    const tr = rows[i];
    const wrap = tr.cells[0].firstChild;
    const idxEl = wrap.children[0];
    const dotEl = wrap.children[1];
    const nameEl = wrap.children[2];
    const scoreTd = tr.cells[1];

    idxEl.className = 'cr-idx' + (i === 0 ? ' r1' : i === 1 ? ' r2' : i === 2 ? ' r3' : '');
    idxEl.textContent = '#' + (i + 1);
    dotEl.style.background = col;
    nameEl.textContent = String(name);
    wrap.title = String(name);
    scoreTd.textContent = Number(normVal || 0).toFixed(4);
    scoreTd.title = avgVal != null
      ? ('归一化累计分 Score_j = ' + Number(normVal || 0).toFixed(4) + ' · 时间段均值 Score\'_j = ' + avgVal.toFixed(4))
      : ('归一化累计分 Score_j = ' + Number(normVal || 0).toFixed(4));
  }
}

function updateRankTable(ranking, realtime) {
  const tbody = $('rank-tbody');
  if (!tbody) return;
  const rows = tbody.rows;

  // 确保行数匹配，不破坏滚动容器
  while (rows.length < ranking.length) {
    const tr = document.createElement('tr');
    for (let c = 0; c < 4; c++) tr.appendChild(document.createElement('td'));
    tbody.appendChild(tr);
  }
  while (rows.length > ranking.length) {
    tbody.removeChild(tbody.lastChild);
  }

  for (let i = 0; i < ranking.length; i++) {
    const [name, normVal] = ranking[i];
    const rtVal = Number(realtime[name] || 0);
    const cls = i === 0 ? 'r1' : i === 1 ? 'r2' : i === 2 ? 'r3' : '';
    const cells = rows[i].cells;
    cells[0].className = cls;
    cells[0].textContent = '#' + (i + 1);
    cells[1].className = cls;
    cells[1].textContent = String(name);
    cells[2].textContent = Number(normVal || 0).toFixed(4);
    cells[3].textContent = rtVal.toFixed(4);
  }
}

/* ---------------- 实时得分曲线 & 导出（CSV / PNG） ---------------- */
function roiColor(i) {
  const hue = (i * 137.508) % 180;          // 黄金角，和 showModel.py 一致
  return 'hsl(' + (hue / 180 * 360).toFixed(1) + ', 92%, 56%)';
}

function roiColorForName(name, fallbackNames) {
  const keys = Object.keys(ROIS);
  let idx = keys.indexOf(name);
  if (idx < 0 && fallbackNames) idx = fallbackNames.indexOf(name);
  if (idx < 0) idx = 0;
  return roiColor(idx);
}

function clearScoreHistory() {
  scoreHistory = [];
  historyStartMs = 0;
  lastHistoryNFrames = 0;
  lastHistoryMode = null;
  lastHistoryKeysSig = '';
  const bt = $('chart-rank-tbody');
  if (bt) bt.innerHTML = '';
  updateExportButtons();
  updateChartLegend(null);
  drawScoreChart();
}

function updateExportButtons() {
  const hasData = scoreHistory.length > 0;
  const csvBtn = $('btn-export-csv');
  const pngBtn = $('btn-export-png');
  if (csvBtn) csvBtn.disabled = !hasData;
  if (pngBtn) pngBtn.disabled = !hasData;
}

function recordScoreSample(m) {
  if (!m.mode) return;
  if (m.counted === false) return;            // 画面人数为 0 的帧不计入曲线与 CSV 统计
  const nFrames = Number(m.n_frames || 0);
  const keysSig = Object.keys(m.realtime || {}).join('\x00');
  // 模式变化、ROI 集合增删变化、或服务端帧计数归零（重置）时自动清空旧历史
  if (
    lastHistoryMode !== null &&
    (m.mode !== lastHistoryMode ||
      (lastHistoryKeysSig && keysSig !== lastHistoryKeysSig) ||
      (nFrames > 0 && nFrames < lastHistoryNFrames))
  ) {
    scoreHistory = [];
    historyStartMs = 0;
  }
  lastHistoryMode = m.mode;
  lastHistoryNFrames = nFrames;
  lastHistoryKeysSig = keysSig;

  const now = performance.now();
  if (!historyStartMs) historyStartMs = now;
  const sample = {
    t: (now - historyStartMs) / 1000,
    ts: new Date().toISOString(),
    frame: m.frame_id != null ? Number(m.frame_id) : nFrames,
    n_frames: nFrames,
    mode: m.mode,
    n_heads: Number(m.n_heads || 0),
    realtime: { ...(m.realtime || {}) },
    class_score: m.class_score != null ? Number(m.class_score) : null,
    ranking: Array.isArray(m.ranking) ? m.ranking.map((r) => [String(r[0]), Number(r[1] || 0)]) : null,
  };
  scoreHistory.push(sample);
  if (scoreHistory.length > MAX_HISTORY) scoreHistory.shift();

  updateExportButtons();

  // 限频刷新图例和折线画布（~10Hz），流畅且不拖慢主线程
  if (now - lastChartDrawMs >= 100 || scoreHistory.length <= 2) {
    lastChartDrawMs = now;
    updateChartLegend(sample);
    if (!chartCollapsed) drawScoreChart();
  }
}

function updateChartLegend(latest) {
  const modeTag = $('chart-mode-tag');
  const legEl = $('chart-legend');
  if (!modeTag || !legEl) return;
  legEl.innerHTML = '';

  if (!latest || !latest.mode) {
    modeTag.textContent = '未标注';
    return;
  }
  if (latest.mode === 'classroom') {
    const name = Object.keys(latest.realtime || {})[0] || '焦点区';
    const rt = Number(latest.realtime[name] || 0);
    const avg = latest.class_score != null ? latest.class_score : 0;
    modeTag.textContent = '课堂模式';
    legEl.appendChild(makeLegendItem('#00e5ff', false, name + ' 实时 ' + rt.toFixed(3)));
    legEl.appendChild(makeLegendItem('#ffd54f', true, '累计均值 ' + avg.toFixed(3)));
  } else {
    modeTag.textContent = '展馆模式 (' + Object.keys(latest.realtime || {}).length + ')';
    const rankList = latest.ranking && latest.ranking.length
      ? latest.ranking
      : Object.keys(latest.realtime || {}).map((k) => [k, 0]);
    const names = rankList.map((r) => r[0]);
    for (const [name, norm] of rankList) {
      const col = roiColorForName(name, names);
      legEl.appendChild(makeLegendItem(col, false, name + ' ' + (norm * 100).toFixed(1) + '%'));
    }
  }
}

function makeLegendItem(color, dashed, text) {
  const item = document.createElement('span');
  item.className = 'leg-item';
  const sw = document.createElement('span');
  sw.className = 'leg-swatch' + (dashed ? ' dashed' : '');
  if (!dashed) sw.style.background = color;
  const lb = document.createElement('span');
  lb.textContent = text;
  item.appendChild(sw);
  item.appendChild(lb);
  return item;
}

function getSeriesNames(history) {
  const seen = new Set();
  const ordered = [];
  // 先按当前 ROI 顺序排，保证颜色与左画面一致
  for (const k of Object.keys(ROIS)) {
    seen.add(k);
    ordered.push(k);
  }
  for (let i = 0; i < history.length; i++) {
    for (const k of Object.keys(history[i].realtime || {})) {
      if (!seen.has(k)) { seen.add(k); ordered.push(k); }
    }
  }
  return ordered;
}

function drawScoreChartToContext(ctx, cssW, cssH, forExport) {
  const emptyEl = $('chart-empty');
  ctx.clearRect(0, 0, cssW, cssH);
  ctx.fillStyle = forExport ? '#14161a' : '#161a20';
  ctx.fillRect(0, 0, cssW, cssH);

  if (!scoreHistory.length) {
    if (!forExport && emptyEl) emptyEl.classList.remove('hidden');
    return;
  }
  if (!forExport && emptyEl) emptyEl.classList.add('hidden');

  const latest = scoreHistory[scoreHistory.length - 1];
  const mode = latest.mode;
  const seriesNames = mode === 'classroom'
    ? [Object.keys(latest.realtime || {})[0] || '焦点区']
    : getSeriesNames(scoreHistory);

  const padTop = forExport ? 64 : 12;
  const padBottom = forExport ? 36 : 22;
  const padLeft = forExport ? 54 : 42;
  const padRight = forExport ? 26 : 14;
  const plotW = Math.max(10, cssW - padLeft - padRight);
  const plotH = Math.max(10, cssH - padTop - padBottom);

  // 导出模式下顶部绘制标题与图例
  if (forExport) {
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 18px "Microsoft YaHei", sans-serif';
    const title = mode === 'classroom'
      ? 'GazeFollow 课堂注意力实时得分曲线（Score_k & Score_class）'
      : 'GazeFollow 展馆艺术品关注度实时得分曲线';
    ctx.fillText(title, padLeft, 28);

    ctx.fillStyle = '#9aa0a6';
    ctx.font = '12px Consolas, "Microsoft YaHei", monospace';
    const info = '共 ' + scoreHistory.length + ' 帧 · 时长 ' +
      latest.t.toFixed(1) + 's · 导出时间 ' + new Date().toLocaleString();
    ctx.fillText(info, cssW - padRight - ctx.measureText(info).width, 28);

    // 图例行
    let lx = padLeft;
    const ly = 48;
    ctx.font = '12px "Microsoft YaHei", Consolas, sans-serif';
    if (mode === 'classroom') {
      const avg = latest.class_score != null ? latest.class_score : 0;
      const items = [
        { col: '#00e5ff', dash: false, txt: seriesNames[0] + ' 实时 Score_k' },
        { col: '#ffd54f', dash: true, txt: '累计均值 Score_class = ' + avg.toFixed(4) },
      ];
      for (const it of items) {
        ctx.strokeStyle = it.col;
        ctx.lineWidth = 2.5;
        ctx.setLineDash(it.dash ? [5, 4] : []);
        ctx.beginPath(); ctx.moveTo(lx, ly - 4); ctx.lineTo(lx + 18, ly - 4); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = '#dce2e8';
        ctx.fillText(it.txt, lx + 24, ly);
        lx += 36 + ctx.measureText(it.txt).width;
      }
    } else {
      const normMap = {};
      for (const [k, v] of (latest.ranking || [])) normMap[k] = v;
      for (const name of seriesNames) {
        const col = roiColorForName(name, seriesNames);
        const pct = normMap[name] != null ? (' (' + (normMap[name] * 100).toFixed(1) + '%)') : '';
        const txt = name + pct;
        if (lx + 24 + ctx.measureText(txt).width > cssW - padRight) break;
        ctx.strokeStyle = col;
        ctx.lineWidth = 2.5;
        ctx.beginPath(); ctx.moveTo(lx, ly - 4); ctx.lineTo(lx + 16, ly - 4); ctx.stroke();
        ctx.fillStyle = '#dce2e8';
        ctx.fillText(txt, lx + 20, ly);
        lx += 32 + ctx.measureText(txt).width;
      }
    }
  }

  // 计算纵轴动态上限，兼顾低分清晰度与稳定性
  let maxVal = 0.05;
  for (let i = 0; i < scoreHistory.length; i++) {
    const rt = scoreHistory[i].realtime || {};
    for (const k of seriesNames) {
      const v = Number(rt[k] || 0);
      if (v > maxVal) maxVal = v;
    }
  }
  if (mode === 'classroom' && latest.class_score != null && latest.class_score > maxVal) {
    maxVal = latest.class_score;
  }
  const yMax = maxVal <= 0.2 ? 0.25 : maxVal <= 0.45 ? 0.5 : maxVal <= 0.75 ? 0.8 : 1.0;

  const tMin = scoreHistory[0].t;
  const tMax = Math.max(tMin + 1, latest.t);
  const xOf = (t) => padLeft + ((t - tMin) / (tMax - tMin)) * plotW;
  const yOf = (v) => padTop + (1 - Math.max(0, Math.min(yMax, v)) / yMax) * plotH;

  // 水平网格线 & Y 轴刻度
  const yTicks = 4;
  ctx.font = (forExport ? '11px' : '10px') + ' Consolas, monospace';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= yTicks; i++) {
    const val = (yMax / yTicks) * i;
    const y = yOf(val);
    ctx.strokeStyle = i === 0 ? '#323842' : '#232830';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(padLeft, y); ctx.lineTo(padLeft + plotW, y); ctx.stroke();
    ctx.fillStyle = '#8b939d';
    const label = val.toFixed(2);
    ctx.fillText(label, padLeft - ctx.measureText(label).width - 6, y);
  }

  // X 轴时间刻度
  ctx.textBaseline = 'top';
  const xTicks = forExport ? 6 : 5;
  for (let i = 0; i <= xTicks; i++) {
    const tv = tMin + ((tMax - tMin) / xTicks) * i;
    const x = xOf(tv);
    ctx.strokeStyle = '#232830';
    ctx.beginPath(); ctx.moveTo(x, padTop); ctx.lineTo(x, padTop + plotH); ctx.stroke();
    const tLabel = tv.toFixed(0) + 's';
    const tw = ctx.measureText(tLabel).width;
    const tx = Math.max(padLeft, Math.min(padLeft + plotW - tw, x - tw / 2));
    ctx.fillStyle = '#8b939d';
    ctx.fillText(tLabel, tx, padTop + plotH + 5);
  }

  // 点数过多时按画布像素宽等距下采样，保证万级样本也丝滑绘制
  const step = Math.max(1, Math.floor(scoreHistory.length / Math.max(120, Math.floor(plotW))));

  if (mode === 'classroom') {
    const key = seriesNames[0];
    ctx.beginPath();
    let firstX = null, lastX = null;
    for (let i = 0; i < scoreHistory.length; i += step) {
      const pt = scoreHistory[i];
      const x = xOf(pt.t);
      const y = yOf(Number((pt.realtime || {})[key] || 0));
      if (firstX === null) { ctx.moveTo(x, y); firstX = x; }
      else ctx.lineTo(x, y);
      lastX = x;
    }
    // 总是补画最后一个真实点
    if ((scoreHistory.length - 1) % step !== 0) {
      const pt = latest;
      const x = xOf(pt.t);
      const y = yOf(Number((pt.realtime || {})[key] || 0));
      ctx.lineTo(x, y);
      lastX = x;
    }
    ctx.strokeStyle = '#00e5ff';
    ctx.lineWidth = forExport ? 2.2 : 1.8;
    ctx.stroke();

    // 淡青填充
    if (firstX !== null && lastX !== null) {
      ctx.lineTo(lastX, padTop + plotH);
      ctx.lineTo(firstX, padTop + plotH);
      ctx.closePath();
      const grad = ctx.createLinearGradient(0, padTop, 0, padTop + plotH);
      grad.addColorStop(0, 'rgba(0, 229, 255, 0.24)');
      grad.addColorStop(1, 'rgba(0, 229, 255, 0.01)');
      ctx.fillStyle = grad;
      ctx.fill();
    }

    // 累计均值虚线 Score_class
    if (latest.class_score != null) {
      const avgY = yOf(latest.class_score);
      ctx.save();
      ctx.strokeStyle = '#ffd54f';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(padLeft, avgY);
      ctx.lineTo(padLeft + plotW, avgY);
      ctx.stroke();
      ctx.restore();

      const avgTxt = '均值 ' + latest.class_score.toFixed(3);
      ctx.font = '10px Consolas, "Microsoft YaHei", monospace';
      const tw = ctx.measureText(avgTxt).width;
      const bx = padLeft + plotW - tw - 8;
      const by = Math.max(padTop + 2, avgY - 15);
      ctx.fillStyle = 'rgba(20, 22, 26, 0.85)';
      ctx.fillRect(bx - 3, by - 1, tw + 6, 14);
      ctx.fillStyle = '#ffd54f';
      ctx.textBaseline = 'top';
      ctx.fillText(avgTxt, bx, by);
    }
  } else {
    // 展馆多目标折线（每个 ROI 一条独立颜色折线 + 末端圆点标记）
    for (const name of seriesNames) {
      const col = roiColorForName(name, seriesNames);
      ctx.beginPath();
      let started = false;
      let lastX = null, lastY = null;
      for (let i = 0; i < scoreHistory.length; i += step) {
        const pt = scoreHistory[i];
        const x = xOf(pt.t);
        const y = yOf(Number((pt.realtime || {})[name] || 0));
        if (!started) { ctx.moveTo(x, y); started = true; }
        else ctx.lineTo(x, y);
        lastX = x; lastY = y;
      }
      if ((scoreHistory.length - 1) % step !== 0) {
        const x = xOf(latest.t);
        const y = yOf(Number((latest.realtime || {})[name] || 0));
        ctx.lineTo(x, y);
        lastX = x; lastY = y;
      }
      ctx.strokeStyle = col;
      ctx.lineWidth = forExport ? 2.2 : 1.8;
      ctx.stroke();
      if (lastX !== null && lastY !== null) {
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(lastX, lastY, forExport ? 3.2 : 2.6, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
}

function drawScoreChart() {
  const cv = $('score-chart');
  const wrap = $('chart-canvas-wrap') || $('chart-body');
  if (!cv || !wrap || chartCollapsed) return;
  const cw = wrap.clientWidth, ch = wrap.clientHeight;
  if (!cw || !ch) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const bw = Math.round(cw * dpr), bh = Math.round(ch * dpr);
  if (cv.width !== bw || cv.height !== bh) {
    cv.width = bw;
    cv.height = bh;
  }
  const ctx = cv.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  drawScoreChartToContext(ctx, cw, ch, false);
  ctx.restore();
}

function csvCell(v) {
  const s = String(v == null ? '' : v);
  return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}

function exportScoreCSV() {
  if (!scoreHistory.length) { flash('暂无可导出的得分数据'); return; }
  const latest = scoreHistory[scoreHistory.length - 1];
  const mode = latest.mode;
  const names = mode === 'classroom'
    ? [Object.keys(latest.realtime || {})[0] || '焦点区']
    : getSeriesNames(scoreHistory);

  const lines = [];
  if (mode === 'classroom') {
    const target = names[0];
    lines.push(['帧序号', '时间(s)', '时间戳', '检测人数', target + ' 实时得分(Score_k)', '累计得分(Score_class)'].map(csvCell).join(','));
    for (const pt of scoreHistory) {
      const rt = Number((pt.realtime || {})[target] || 0).toFixed(6);
      const avg = pt.class_score != null ? pt.class_score.toFixed(6) : '';
      lines.push([pt.n_frames || pt.frame, pt.t.toFixed(3), pt.ts, pt.n_heads, rt, avg].map(csvCell).join(','));
    }
  } else {
    lines.push(['帧序号', '时间(s)', '时间戳', '检测人数', ...names.map((n) => n + ' 实时得分(Score_jk)')].map(csvCell).join(','));
    const sums = {};
    for (const n of names) sums[n] = 0;
    for (const pt of scoreHistory) {
      const vals = names.map((n) => {
        const v = Number((pt.realtime || {})[n] || 0);
        sums[n] += v;
        return v.toFixed(6);
      });
      lines.push([pt.n_frames || pt.frame, pt.t.toFixed(3), pt.ts, pt.n_heads, ...vals].map(csvCell).join(','));
    }
    // 末尾追加时间段汇总与排名（严格按 readme 公式）
    const totalN = scoreHistory.length || 1;
    const avgs = names.map((n) => [n, sums[n] / totalN]);
    const avgSum = avgs.reduce((acc, kv) => acc + kv[1], 0) || 1e-9;
    const ranked = avgs
      .map(([n, a]) => [n, a, a / avgSum])
      .sort((a, b) => b[2] - a[2]);
    lines.push('');
    lines.push(['名次', '艺术品名称', '时间段平均得分(Score\'_j)', '归一化得分(Score_j)'].map(csvCell).join(','));
    ranked.forEach(([n, a, norm], idx) => {
      lines.push([idx + 1, n, a.toFixed(6), norm.toFixed(6)].map(csvCell).join(','));
    });
  }

  const blob = new Blob(['\uFEFF' + lines.join('\r\n')], { type: 'text/csv;charset=utf-8' });
  triggerDownload(blob, 'gazefollow_scores_' + mode + '_' + timeStampTag() + '.csv');
  flash('已导出 CSV（共 ' + scoreHistory.length + ' 帧）');
}

function exportChartPNG() {
  if (!scoreHistory.length) { flash('暂无可导出的曲线图'); return; }
  const mode = scoreHistory[scoreHistory.length - 1].mode || 'scores';
  const off = document.createElement('canvas');
  const w = 1200, h = 420;
  off.width = w;
  off.height = h;
  const ctx = off.getContext('2d');
  drawScoreChartToContext(ctx, w, h, true);
  off.toBlob((blob) => {
    if (!blob) return;
    triggerDownload(blob, 'gazefollow_chart_' + mode + '_' + timeStampTag() + '.png');
    flash('已导出高清曲线截图 PNG');
  }, 'image/png');
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function setupChartControls() {
  $('btn-export-csv').onclick = exportScoreCSV;
  $('btn-export-png').onclick = exportChartPNG;
  $('btn-toggle-chart').onclick = () => {
    chartCollapsed = !chartCollapsed;
    $('chart-panel').classList.toggle('collapsed', chartCollapsed);
    $('btn-toggle-chart').textContent = chartCollapsed ? '展开' : '折叠';
    if (!chartCollapsed) {
      requestAnimationFrame(() => drawScoreChart());
    }
    requestAnimationFrame(() => drawRoiOverlay());
  };
}

/* ---------------- 帧采集（左画面 -> 推理服务） ---------------- */
function startCaptureLoop() {
  const v = $('left-video');
  const tick = () => { sendFrame(); if (v.requestVideoFrameCallback) v.requestVideoFrameCallback(tick); };
  if (v.requestVideoFrameCallback) v.requestVideoFrameCallback(tick);
  setInterval(sendFrame, 40);
}

function sendFrame() {
  const v = $('left-video');
  if (!v || !v.videoWidth || !ses || ses.readyState !== 1 || sending) return;
  if (pipeState !== 'ready') return;          // 模型未就绪时不空转编码发帧
  sending = true;
  const w = 640, h = Math.max(2, Math.round(640 * v.videoHeight / v.videoWidth));
  if (capCanvas.width !== w || capCanvas.height !== h) { capCanvas.width = w; capCanvas.height = h; }
  capCtx.drawImage(v, 0, 0, w, h);
  capCanvas.toBlob((blob) => {
    sending = false;
    if (!blob) return;
    blob.arrayBuffer().then((ab) => {
      if (!ses || ses.readyState !== 1 || pipeState !== 'ready') return;
      const fid = ++frameSeq;
      cacheSentFrame(fid, blob);
      const head = new ArrayBuffer(18);
      const hd = new DataView(head);
      hd.setUint8(0, 0x46); hd.setUint8(1, 0x31);            // 'F1'
      hd.setBigUint64(2, BigInt(fid));
      hd.setFloat64(10, performance.now());
      const out = new Uint8Array(18 + ab.byteLength);
      out.set(new Uint8Array(head), 0);
      out.set(new Uint8Array(ab), 18);
      try { ses.send(out); } catch (e) { /* ignore */ }
    });
  }, 'image/jpeg', 0.85);
}

/* ---------------- ROI 标注与叠加 ---------------- */
function srcMode() { return $('src-select').value; }

function videoRect() {
  const box = $('left-box'), v = $('left-video');
  const vw = v.videoWidth || 1280, vh = v.videoHeight || 720;
  const cw = box.clientWidth, ch = box.clientHeight;
  const s = Math.min(cw / vw, ch / vh);
  const w = vw * s, h = vh * s;
  return { x: (cw - w) / 2, y: (ch - h) / 2, w, h, vw, vh };
}

function drawRoiOverlay() {
  const box = $('left-box'), cv = $('left-overlay');
  const cw = box.clientWidth, ch = box.clientHeight;
  if (!cw || !ch) return;
  if (cv.width !== cw || cv.height !== ch) { cv.width = cw; cv.height = ch; }
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, cw, ch);
  // 标定完成后的 ROI 不再在左栏画固定矩形框（改为右栏展示跟随物体的实时分割掩码），
  // 左栏仅在正在按住鼠标拖框的过程中显示临时虚线选框。
  if (marking && markStart && markCur) {
    ctx.strokeStyle = '#00e5ff';
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(markStart.x, markStart.y, markCur.x - markStart.x, markCur.y - markStart.y);
    ctx.setLineDash([]);
  }
}

function setupMarking() {
  const box = $('left-box');
  box.addEventListener('mousedown', (ev) => {
    if (!marking) return;
    const rect = box.getBoundingClientRect();
    markStart = { x: ev.clientX - rect.left, y: ev.clientY - rect.top };
    markCur = { ...markStart };
  });
  box.addEventListener('mousemove', (ev) => {
    if (!marking || !markStart) return;
    const rect = box.getBoundingClientRect();
    markCur = { x: ev.clientX - rect.left, y: ev.clientY - rect.top };
  });
  box.addEventListener('mouseup', () => {
    if (!marking || !markStart || !markCur) return;
    const r = videoRect();
    const toN = (px, py) => {
      const nx = (px - r.x) / r.w, ny = (py - r.y) / r.h;
      return [Math.min(1, Math.max(0, nx)), Math.min(1, Math.max(0, ny))];
    };
    const [nx1, ny1] = toN(markStart.x, markStart.y);
    const [nx2, ny2] = toN(markCur.x, markCur.y);
    markStart = null; markCur = null;
    const w = Math.abs(nx2 - nx1), h = Math.abs(ny2 - ny1);
    if (w < 0.01 || h < 0.01) return;         // 太小的框忽略
    pendingBox = [
      Math.min(nx1, nx2), Math.min(ny1, ny2),
      Math.max(nx1, nx2), Math.max(ny1, ny2),
    ];
    openModal('roi' + (Object.keys(ROIS).length + 1));
  });
}

function openModal(defaultName) {
  const modal = $('modal');
  const input = $('modal-input');
  input.value = defaultName;
  modal.classList.remove('hidden');
  input.focus();
  input.select();
  const confirm = () => {
    const name = input.value.trim() || defaultName;
    ROIS[name] = { box: pendingBox };
    pendingBox = null;
    modal.classList.add('hidden');
    renderRoiList();
    localStorage.setItem('gf_rois_' + ROOM, JSON.stringify(ROIS));
    // 标完即自动同步到后端（避免忘了点「应用 ROI」导致折线仍停留在旧数量）
    syncRoisToServer(true);
  };
  const cancel = () => {
    pendingBox = null;
    modal.classList.add('hidden');
  };
  input.onkeydown = (e) => {
    if (e.key === 'Enter') confirm();
    else if (e.key === 'Escape') cancel();
  };
  $('modal-ok').onclick = confirm;
  $('modal-cancel').onclick = cancel;
}

function renderRoiList() {
  const ul = $('roi-list');
  ul.innerHTML = '';
  let idx = 0;
  for (const name in ROIS) {
    const li = document.createElement('li');
    const wrap = document.createElement('span');
    wrap.className = 'roi-item-name';
    const dot = document.createElement('span');
    dot.className = 'roi-dot';
    dot.style.background = roiColor(idx++);
    const span = document.createElement('span');
    span.textContent = name;
    wrap.appendChild(dot);
    wrap.appendChild(span);

    const del = document.createElement('button');
    del.textContent = '删除';
    del.className = 'del';
    del.onclick = () => {
      delete ROIS[name];
      delete roiVisible[name];
      renderRoiList();
      localStorage.setItem('gf_rois_' + ROOM, JSON.stringify(ROIS));
      syncRoisToServer(true);
    };
    li.appendChild(wrap);
    if (name in roiVisible && roiVisible[name] !== undefined) {
      const st = document.createElement('span');
      st.className = 'roi-state' + (roiVisible[name] ? ' on' : '');
      st.textContent = roiVisible[name] ? '跟踪中' : '已离画';
      li.appendChild(st);
    }
    li.appendChild(del);
    ul.appendChild(li);
  }
}

function syncRoisToServer(autoTriggered) {
  const n = Object.keys(ROIS).length;
  const label = n === 0 ? '未标注' : n === 1 ? '课堂模式' : '展馆模式（' + n + ' 个目标）';
  clearScoreHistory();
  if (n === 0) {
    renderScores({ mode: null });
    if (pipeState === 'ready') sendCtrl({ type: 'roi', rois: {} });
    return;
  }
  if (pipeState !== 'ready') {
    if (!autoTriggered) flash('模型尚未就绪，就绪后会自动下发 ROI');
    return;
  }
  sendCtrl({ type: 'roi', rois: ROIS });
  flash((autoTriggered ? '已自动同步 ROI：' : '已下发 ROI：') + label);
}

function setupControls() {
  $('btn-mark').onclick = () => {
    marking = !marking;
    $('btn-mark').classList.toggle('active', marking);
    $('left-box').classList.toggle('marking', marking);
    $('btn-mark').textContent = marking ? '标注中…（拖框）' : '标注 ROI';
    if (marking) flash('在左画面按住拖框；1 个框=课堂，2 个以上=展馆（标完自动生效）');
  };
  $('btn-apply-roi').onclick = () => {
    if (!Object.keys(ROIS).length) { flash('先标注至少一个框'); return; }
    syncRoisToServer(false);
  };
  $('btn-clear-roi').onclick = () => {
    ROIS = {};
    renderRoiList();
    localStorage.removeItem('gf_rois_' + ROOM);
    syncRoisToServer(true);
  };
  $('btn-reset-scores').onclick = () => {
    clearScoreHistory();
    sendCtrl({ type: 'reset' });
  };
  $('btn-reseg').onclick = () => {
    if (!Object.keys(ROIS).length) { flash('请先标注 ROI'); return; }
    sendCtrl({ type: 'resegment' });
  };
  $('btn-reset-heat').onclick = () => sendCtrl({ type: 'reset_heat' });
  $('chk-seg-mask').onchange = () => {
    sendCtrl({ type: 'params', enable_seg: $('chk-seg-mask').checked });
  };
  $('mode-select').onchange = () => {
    const m = $('mode-select').value;
    updateHeatLegend(m);
    sendCtrl({ type: 'params', right_mode: m });
  };
  $('chk-sync-frames').onchange = () => {
    syncFramesEnabled = $('chk-sync-frames').checked;
    const lbl = $('sync-label');
    if (lbl) lbl.textContent = syncFramesEnabled ? '同帧同步' : '实时直播';
    if (!syncFramesEnabled) {
      clearSyncFrames();
      flash('已关闭同帧同步：左栏直接显示原始直播画面');
    } else {
      flash('已开启左右同帧同步：左栏将与右栏推理结果同帧刷新');
    }
  };
  $('src-select').onchange = () => {
    const v = $('left-video');
    if (srcMode() === 'file') {
      $('file-input').click();
    } else {
      clearSyncFrames();
      v.pause();
      v.src = '';
      v.loop = false;
      if (remoteStream) { v.srcObject = remoteStream; v.play().catch(() => {}); }
      $('src-label').textContent = remoteStream ? '手机直播' : '等待手机';
      $('left-placeholder').classList.toggle('hidden', !!remoteStream);
    }
  };
  $('file-input').onchange = () => {
    const f = $('file-input').files[0];
    if (!f) { $('src-select').value = srcMode() === 'phone' ? 'phone' : 'file'; return; }
    clearSyncFrames();
    const v = $('left-video');
    v.srcObject = null;
    v.loop = true;
    v.src = URL.createObjectURL(f);
    v.play().catch(() => {});
    $('src-select').value = 'file';
    $('src-label').textContent = '本地视频测试';
    $('left-placeholder').classList.add('hidden');
    flash('已切换到本地视频测试模式（完整推理链路不变）');
  };
}

/* =============================================================
 * 手机端
 * ============================================================= */
let phoneStream = null;

if (IS_PHONE) initPhone();

function initPhone() {
  if (!ROOM) {
    $('phone-status').textContent = '请输入电脑页面上显示的房号';
    $('phone-room').innerHTML =
      '<input id="room-input" type="text" placeholder="房号（如 A1B2C3）" maxlength="32">' +
      '<button id="room-go">连接</button>';
    $('room-input').onkeydown = (e) => { if (e.key === 'Enter') $('room-go').click(); };
    $('room-go').onclick = () => {
      ROOM = $('room-input').value.trim().toUpperCase();
      if (!ROOM) return;
      location.href = '/?role=phone&room=' + encodeURIComponent(ROOM);
    };
    return;
  }
  $('phone-room').textContent = '房间 ' + ROOM;
  $('phone-retry').onclick = () => location.reload();
  connectPhoneSignal();
}

function setPhoneStatus(text, isError) {
  $('phone-status').textContent = text;
  $('phone-status').style.color = isError ? '#ff5252' : '#00e5ff';
  $('phone-retry').classList.toggle('hidden', !isError);
}

function connectPhoneSignal() {
  try { sig && sig.close(); } catch (e) { /* ignore */ }
  sig = new WebSocket(WS_BASE + '/ws?role=phone&room=' + encodeURIComponent(ROOM));
  sig.onopen = () => setPhoneStatus('已连接信令服务器');
  sig.onclose = () => setPhoneStatus('与电脑端的连接已断开', true);
  sig.onerror = () => { /* onclose 兜底 */ };
  sig.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === 'error') { setPhoneStatus(m.msg, true); return; }
    if (m.type === 'status') {
      setPhoneStatus(m.text);
      if (!phoneStream) startPhoneStream();      // 首次收到欢迎信息即请求摄像头
    }
    if (m.type === 'peer' && m.event === 'left') setPhoneStatus('电脑端已断开，请稍候…');
    if (m.type === 'relay') onPhoneSignal(m.data);
  };
}

async function startPhoneStream() {
  try {
    phoneStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: 'environment',               // 后置摄像头（拍教室/展馆场景）
        width: { ideal: 1280 }, height: { ideal: 720 },
      },
      audio: false,
    });
  } catch (e) {
    if (e.name === 'NotAllowedError') setPhoneStatus('摄像头权限被拒绝：请在浏览器设置里允许后刷新', true);
    else if (e.name === 'NotFoundError') setPhoneStatus('没有找到摄像头', true);
    else setPhoneStatus('无法打开摄像头：' + e.message, true);
    return;
  }
  const pv = $('phone-preview');
  pv.srcObject = phoneStream;
  pv.play().catch(() => {});
  setPhoneStatus('摄像头已打开，正在建立视频通道…');

  ensurePhonePeer();
  phoneStream.getTracks().forEach((t) => pc.addTrack(t, phoneStream));
  const offer = await pc.createOffer();
  await pc.setLocalDescription(offer);
  if (sig && sig.readyState === 1) {
    sig.send(JSON.stringify({ type: 'relay', data: { kind: 'offer', sdp: offer.sdp } }));
  }
}

function ensurePhonePeer() {
  if (pc) return;
  pc = new RTCPeerConnection({
    iceServers: [{ urls: 'stun:stun.l.google.com:19302' }],
  });
  pc.onicecandidate = (ev) => {
    if (ev.candidate && sig && sig.readyState === 1) {
      sig.send(JSON.stringify({ type: 'relay', data: { kind: 'ice', candidate: ev.candidate } }));
    }
  };
  pc.onconnectionstatechange = () => {
    if (pc.connectionState === 'connected') setPhoneStatus('视频通道已建立，正在推流…');
    if (pc.connectionState === 'failed') setPhoneStatus('视频通道失败，正在重试…');
  };
}

async function onPhoneSignal(d) {
  if (!pc) return;
  try {
    if (d.kind === 'answer') {
      await pc.setRemoteDescription({ type: 'answer', sdp: d.sdp });
    } else if (d.kind === 'ice' && d.candidate) {
      await pc.addIceCandidate(d.candidate);
    }
  } catch (e) { console.warn('phone signal', e); }
}
