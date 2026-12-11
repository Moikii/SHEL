import { Detector } from "./detector.js";
import { JassGame, PLAYER_COUNTS, SUITS, cardName } from "./jass.js";

const EXAMPLES = [
  ["examples/table-1.jpg", "Real photo"],
  ["examples/table-2.jpg", "Real photo"],
  ["examples/table-3.jpg", "Real photo"],
  ["examples/synthetic-1.jpg", "Synthetic test image"],
  ["examples/synthetic-2.jpg", "Synthetic test image"],
  ["examples/synthetic-3.jpg", "Synthetic test image"],
];
const MAX_VIEW_WIDTH = 1280;

const $ = (id) => document.getElementById(id);
const view = $("view");
const context = view.getContext("2d");
const video = document.createElement("video");
video.playsInline = true;
video.muted = true;

let detector = null;
let game = null;
let stream = null;

function setStatus(text) {
  $("status").textContent = text;
}

function fill(select, options, selected) {
  select.replaceChildren(
    ...options.map(([value, label]) => new Option(label, value, false, value === selected)),
  );
}

// ---- drawing -------------------------------------------------------------------------------

function draw(source, detections) {
  const width = source.videoWidth || source.naturalWidth;
  const height = source.videoHeight || source.naturalHeight;
  const scale = Math.min(1, MAX_VIEW_WIDTH / width);
  view.width = Math.round(width * scale);
  view.height = Math.round(height * scale);
  context.drawImage(source, 0, 0, view.width, view.height);
  $("placeholder").hidden = true;

  const line = Math.max(2, view.width / 300);
  context.lineWidth = line;
  context.font = `600 ${Math.max(14, view.width / 45)}px system-ui, sans-serif`;
  context.textBaseline = "top";
  for (const { card, score, box } of detections) {
    const [x0, y0, x1, y1] = box.map((v) => v * scale);
    const counted = game?.playedCards.has(card);
    const color = counted ? "#2e7d32" : "#d32f2f";
    context.strokeStyle = color;
    context.strokeRect(x0, y0, x1 - x0, y1 - y0);
    const label = `${cardName(card)} ${Math.round(score * 100)}%`;
    const textWidth = context.measureText(label).width;
    const textHeight = parseInt(context.font.split(" ")[1], 10) * 1.3;
    const top = y0 >= textHeight ? y0 - textHeight : y0;
    context.fillStyle = color;
    context.fillRect(x0 - line / 2, top, textWidth + 8, textHeight);
    context.fillStyle = "#fff";
    context.fillText(label, x0 + 4 - line / 2, top + 2);
  }
}

// ---- score keeping -------------------------------------------------------------------------

function feedGame(detections, frames = 1) {
  if (!game) return;
  const cards = detections.map((d) => d.card);
  for (let i = 0; i < frames; i++) game.update(cards);
  renderGame();
}

function renderGame() {
  $("scoreboard").hidden = !game;
  $("game-button").textContent = game ? "End game" : "Start game";
  for (const id of ["trump", "players", "teams"]) $(id).disabled = Boolean(game);
  if (!game) return;

  const nextTeam = game.teams ? game.nextPlayer % 2 : game.nextPlayer;
  $("standings").replaceChildren(
    ...game.standings().map(([name, score], index) => {
      const box = document.createElement("div");
      box.className = !game.finished && index === nextTeam ? "next" : "";
      box.append(name, Object.assign(document.createElement("b"), { textContent: score }));
      return box;
    }),
  );
  $("winner").hidden = !game.finished;
  $("winner").textContent = game.finished ? `🏆 ${game.leaders().join(" and ")} won!` : "";
  $("next-player").textContent = game.finished ? "" : `– next: Player ${game.nextPlayer + 1}`;
  $("current-trick").replaceChildren(
    ...game.currentTrick.map((card) => Object.assign(document.createElement("li"), { textContent: cardName(card) })),
  );
  $("tricks").replaceChildren(
    ...[...game.tricks].reverse().map((trick) => {
      const row = document.createElement("tr");
      for (const text of [
        trick.number,
        trick.cards.map(cardName).join(", "),
        `Player ${trick.winner + 1}`,
        trick.points + (trick.isLast ? " (incl. 5 for the last trick)" : ""),
      ]) {
        row.append(Object.assign(document.createElement("td"), { textContent: text }));
      }
      return row;
    }),
  );
}

$("settings").addEventListener("submit", (event) => {
  event.preventDefault();
  if (game) {
    game = null;
  } else {
    const players = Number($("players").value);
    game = new JassGame({
      players,
      trump: $("trump").value,
      teams: $("teams").checked && players % 2 === 0,
      stableFrames: Number($("stable-frames").value),
    });
    fill(
      $("bonus-player"),
      Array.from({ length: players }, (_, i) => [String(i), `Player ${i + 1}`]),
    );
  }
  renderGame();
});

$("bonus").addEventListener("submit", (event) => {
  event.preventDefault();
  const points = Number($("bonus-points").value);
  if (game && points > 0) game.addBonus(Number($("bonus-player").value), points);
  renderGame();
});

$("players").addEventListener("change", () => {
  const even = Number($("players").value) % 2 === 0;
  $("teams").disabled = !even;
  $("teams").checked = Number($("players").value) === 4;
});

for (const [input, output, digits] of [
  ["confidence", "confidence-value", 2],
  ["stable-frames", "stable-value", 0],
]) {
  $(input).addEventListener("input", () => ($(output).textContent = Number($(input).value).toFixed(digits)));
}

// ---- camera --------------------------------------------------------------------------------

function stopCamera() {
  stream?.getTracks().forEach((track) => track.stop());
  stream = null;
  $("camera-button").textContent = "Start camera";
}

async function startCamera(deviceId) {
  stopCamera();
  const constraints = deviceId
    ? { deviceId: { exact: deviceId } }
    : { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } };
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: constraints, audio: false });
  } catch (error) {
    setStatus(`The camera could not be started: ${error.message}`);
    return;
  }
  video.srcObject = stream;
  await video.play();
  $("camera-button").textContent = "Stop camera";
  document.querySelectorAll(".examples button").forEach((b) => b.classList.remove("active"));

  const cameras = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  const current = stream.getVideoTracks()[0].getSettings().deviceId;
  fill($("camera-select"), cameras.map((c, i) => [c.deviceId, c.label || `Camera ${i + 1}`]), current);
  $("camera-select").hidden = cameras.length < 2;
  cameraLoop(stream);
}

async function cameraLoop(activeStream) {
  let frames = 0;
  let since = performance.now();
  while (stream === activeStream) {
    const detections = await detector.detect(video, Number($("confidence").value));
    if (stream !== activeStream) break;
    feedGame(detections);
    draw(video, detections);
    frames++;
    if (performance.now() - since > 1000) {
      setStatus(`${(frames * 1000 / (performance.now() - since)).toFixed(1)} frames/s on ${backendName()}`);
      [frames, since] = [0, performance.now()];
    }
    await new Promise(requestAnimationFrame);
  }
}

$("camera-button").addEventListener("click", () => (stream ? stopCamera() : startCamera()));
$("camera-select").addEventListener("change", () => startCamera($("camera-select").value));

// ---- still images --------------------------------------------------------------------------

async function showImage(url) {
  stopCamera();
  const image = new Image();
  image.src = url;
  await image.decode();
  const started = performance.now();
  const detections = await detector.detect(image, Number($("confidence").value));
  const duration = performance.now() - started;
  // a photo is a single frame: count it as often as needed for the cards to count as played
  feedGame(detections, game?.stableFrames ?? 1);
  draw(image, detections);
  setStatus(`${detections.length} card(s) found in ${Math.round(duration)} ms on ${backendName()}`);
}

$("upload").addEventListener("change", () => {
  const [file] = $("upload").files;
  if (file && detector) showImage(URL.createObjectURL(file));
  $("upload").value = "";
});

function backendName() {
  return detector.backend === "webgpu" ? "the GPU (WebGPU)" : "the CPU (WebAssembly)";
}

// ---- start ---------------------------------------------------------------------------------

fill($("trump"), Object.entries(SUITS), "h");
fill($("players"), PLAYER_COUNTS.map((n) => [String(n), String(n)]), "4");
$("examples").replaceChildren(
  ...EXAMPLES.map(([url, label]) => {
    const button = document.createElement("button");
    button.title = label;
    button.append(Object.assign(new Image(), { src: url, alt: label, loading: "lazy" }));
    button.addEventListener("click", () => {
      if (!detector) return;
      document.querySelectorAll(".examples button").forEach((b) => b.classList.remove("active"));
      button.classList.add("active");
      showImage(url);
    });
    return button;
  }),
);

try {
  detector = await Detector.load("model/shel");
  $("camera-button").disabled = !navigator.mediaDevices?.getUserMedia;
  setStatus(`Model loaded, running on ${backendName()}.`);
} catch (error) {
  setStatus(`The model could not be loaded: ${error.message}`);
}
