import { Player } from "./player.js";
import { columns, compare, lines, setFont } from "./captions.js";

const RATE = 25;
const PAGE = crypto.randomUUID();
const PLAY = '<path d="M8 5.2v13.6L19 12z"/>';
const PAUSE = '<path d="M7 5h3.8v14H7zM13.2 5H17v14h-3.8z"/>';
const AGAIN = '<path class="thin" d="M5 12a7.2 7.2 0 1 0 2.3-5.3M4.6 4.2v4h4"/>';
const EARS = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 16v-3.5a8 8 0 0 1 16 0V16M4 14.5h2.5a1 1 0 0 1 1 1v3.5a1 1 0 0 1-1 1H6a2 2 0 0 1-2-2zM20 14.5h-2.5a1 1 0 0 0-1 1v3.5a1 1 0 0 0 1 1h.5a2 2 0 0 0 2-2z"/></svg>';

const find = (selector) => document.querySelector(selector);
const page = {
  tabs: find(".tabs"), open: find(".open"), file: find(".file"), stage: find(".stage"), shot: find(".shot"),
  faces: find(".faces"), notice: find(".notice"), people: find(".people"), score: find(".score"), check: find(".lines"),
  play: find(".play"), icon: find(".play svg"), time: find(".time"), late: find(".late"), line: find(".line"),
  squeeze: find(".squeeze"), toggle: find(".squeeze input"), sound: find(".sound"), wide: find(".wide"), drop: find(".drop"),
};
const player = new Player(find(".clear"), find(".weak"));
const state = {
  scenes: [],
  scene: null,
  chosen: 0,
  changes: [],
  answers: [],
  model: "loading",
  problem: "",
  run: null,
  task: null,
  ended: 0,
  drawn: "",
  cells: new Map(),
  current: -1,
};

function number(index) {
  return String(index + 1).padStart(2, "0");
}

function clock(seconds) {
  const whole = Math.floor(seconds + 0.001);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

function plural(count, one, few, many) {
  const tens = count % 100, ones = count % 10;
  if (tens > 10 && tens < 20) return many;
  if (ones === 1) return one;
  if (ones > 1 && ones < 5) return few;
  return many;
}

function make(tag, name, text) {
  const node = document.createElement(tag);
  if (name) node.className = name;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function ask(path, options) {
  let answer;
  try {
    answer = await fetch(path, options);
  } catch {
    throw new Error("Сервер не отвечает. Запустите демонстратор ещё раз.");
  }
  const data = await answer.json().catch(() => ({}));
  if (!answer.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Сервер не смог выполнить запрос.");
  return data;
}

// Сцены

function drawTabs() {
  page.tabs.replaceChildren(...state.scenes.map((scene) => {
    const button = make("button", "", scene.title);
    button.type = "button";
    button.setAttribute("aria-current", String(state.scene?.id === scene.id));
    button.addEventListener("click", () => switchScene(scene.id));
    return button;
  }));
}

async function switchScene(id, person = null) {
  try {
    await openScene(id, person);
  } catch (problem) {
    state.scenes = state.scenes.filter((scene) => !(scene.own && scene.id === id));
    drawTabs();
    notice(problem.message, null, [["Закрыть", closeNotice]]);
  }
}

let opening = 0;

async function openScene(id, person = null) {
  const order = ++opening;
  stopTask();
  state.run?.abort();
  player.pause();
  const scene = await ask(`api/scenes/${id}`);
  if (order !== opening) return;
  const title = state.scenes.find((item) => item.id === id)?.title;
  state.scene = { ...scene, title };
  page.line.disabled = false;
  document.body.classList.remove("empty-stage");
  state.chosen = scene.boxes[person] ? person : scene.select;
  state.answers = [];
  state.problem = "";
  state.drawn = "";
  state.changes = [{ frame: 0, levels: [...scene.levels], squeezed: scene.squeezed }];
  document.body.classList.toggle("own", Boolean(scene.own));
  document.body.classList.toggle("squeezed", scene.squeezed);
  document.body.classList.remove("busy");
  page.toggle.checked = scene.squeezed;
  page.squeeze.hidden = Boolean(scene.own);
  page.line.max = scene.frames / RATE;
  page.notice.hidden = true;
  page.play.disabled = true;
  drawTabs();
  buildFaces();
  buildPeople();
  choose(state.chosen);
  if (state.model === "ready") compute(0);
  try {
    await player.load(scene);
  } catch (problem) {
    state.problem = problem.message;
    state.drawn = "";
  }
  drawButton();
}

function buildFaces() {
  page.faces.replaceChildren(...state.scene.boxes.map((_, i) => {
    const button = make("button", "face");
    button.type = "button";
    button.setAttribute("aria-label", `Выбрать человека ${number(i)}`);
    button.append(make("i"), make("i"), make("i"), make("i"), make("b", "", number(i)));
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      choose(i);
    });
    return button;
  }));
}

function buildPeople() {
  page.people.replaceChildren(...state.scene.boxes.map((_, i) => {
    const person = make("article", "person");
    const mixer = make("div", "mixer");
    const tag = make("button", "tag", number(i));
    tag.type = "button";
    tag.setAttribute("aria-label", `Выбрать человека ${number(i)}`);
    mixer.append(tag);
    if (!state.scene.own) addMixer(mixer, i);
    person.append(mixer, make("p", "said"));
    person.addEventListener("click", () => choose(i));
    return person;
  }));
}

function addMixer(mixer, i) {
  const level = make("div", "level");
  const slider = make("input");
  Object.assign(slider, { type: "range", min: -20, max: 0, step: 1 });
  slider.value = state.scene.levels[i];
  slider.setAttribute("aria-label", `Громкость человека ${number(i)}`);
  level.append(make("i"), slider);
  const value = make("output", "value");
  const solo = make("button", "solo");
  solo.type = "button";
  solo.innerHTML = EARS;
  solo.title = `Слушать только ${number(i)}`;
  solo.setAttribute("aria-label", solo.title);
  solo.setAttribute("aria-pressed", "false");
  const show = () => {
    const text = `${slider.value.replace("-", "−")} дБ`;
    value.textContent = text;
    slider.setAttribute("aria-valuetext", text);
  };
  const change = () => {
    show();
    player.setLevel(i, Number(slider.value));
    remember();
  };
  slider.addEventListener("input", change);
  slider.addEventListener("dblclick", () => {
    slider.value = 0;
    change();
  });
  solo.addEventListener("click", (event) => {
    event.stopPropagation();
    player.setSolo(player.solo === i ? null : i);
    document.querySelectorAll(".solo").forEach((node, k) => node.setAttribute("aria-pressed", String(player.solo === k)));
  });
  show();
  mixer.append(level, value, solo);
}

function choose(i) {
  if (!state.scene || !state.scene.boxes[i]) return;
  state.chosen = i;
  state.drawn = "";
  [...page.faces.children].forEach((node, k) => node.setAttribute("aria-pressed", String(k === i)));
  [...page.people.children].forEach((node, k) => node.classList.toggle("chosen", k === i));
  if (!state.scene.own) history.replaceState(null, "", `#${state.scene.id}/${i + 1}`);
  place();
}

// Широкая сцена занимает весь экран по ширине и обрезается снизу. Обычное видео помещается целиком.
function place() {
  const scene = state.scene;
  if (!scene) return;
  const room = { width: page.stage.clientWidth, height: page.stage.clientHeight };
  const ratio = scene.width / scene.height;
  let width = Math.min(room.width, room.height * ratio);
  let left = (room.width - width) / 2;
  let top = (room.height - width / ratio) / 2;
  if (ratio > 2.4) {
    width = Math.max(room.width, room.height * ratio);
    const box = scene.boxes[state.chosen].find(Boolean);
    left = Math.min(0, Math.max(room.width - width, room.width / 2 - (box[0] + box[2] / 2) * width));
    top = 0;
  }
  Object.assign(page.shot.style, {
    width: `${width}px`, height: `${width / ratio}px`, transform: `translate(${left}px, ${top}px)`,
  });
}

// Расчёт

function now() {
  return Math.min(state.scene.frames - 1, Math.round(player.time * RATE));
}

let waiting = 0;

// Запоминает, с какого кадра действует новая громкость или сжатие: модель получит то же, что слышно.
function remember() {
  if (player.finished) player.seek(0);
  const change = { frame: now(), levels: [...player.levels], squeezed: page.toggle.checked };
  const before = state.changes.filter((item) => item.frame < change.frame);
  state.changes = before.length || change.frame === 0 ? [...before, change] : [change];
  if (state.changes.length > 390) state.changes.splice(1, 1);
  state.run?.abort();
  state.answers = state.answers.filter((answer) => answer.end <= change.frame);
  state.drawn = "";
  clearTimeout(waiting);
  waiting = setTimeout(() => compute(change.frame), 140);
}

// После перемотки ползунки действуют на всю запись так, как стоят сейчас.
function seek(time) {
  if (state.changes.length > 1) {
    state.changes = [{ frame: 0, levels: [...player.levels], squeezed: page.toggle.checked }];
    compute(0);
  }
  player.seek(time);
  drawButton();
}

async function compute(frame) {
  clearTimeout(waiting);
  state.run?.abort();
  if (state.model !== "ready" || !state.scene) return;
  const run = new AbortController();
  state.run = run;
  state.problem = "";
  state.answers = state.answers.filter((answer) => answer.end <= frame);
  let index = 0;
  try {
    const answer = await fetch("api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ page: PAGE, scene: state.scene.id, changes: state.changes }),
      signal: run.signal,
    });
    if (!answer.ok) throw new Error((await answer.json()).detail);
    const reader = answer.body.pipeThrough(new TextDecoderStream()).getReader();
    let rest = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done || run.signal.aborted) break;
      const parts = (rest + value).split("\n");
      rest = parts.pop();
      for (const part of parts) {
        const answer = JSON.parse(part);
        if (answer.error) throw new Error(answer.error);
        state.answers[index] = answer;
        index += 1;
      }
    }
  } catch (problem) {
    if (run.signal.aborted) return;
    state.problem = problem instanceof TypeError ? "Связь с сервером прервалась." : problem.message;
    state.drawn = "";
  }
}

async function waitModel() {
  for (;;) {
    let answer;
    try {
      answer = await ask("api/state");
    } catch (problem) {
      answer = { model: "failed", message: problem.message };
    }
    if (answer.model !== "loading") {
      state.model = answer.model;
      state.drawn = "";
      if (answer.model === "failed") state.problem = answer.message || "Модель не загрузилась.";
      if (state.problem && !state.scene) hint(state.problem);
      drawButton();
      compute(0);
      return;
    }
    await new Promise((done) => setTimeout(done, 400));
  }
}

// Экран

function drawButton() {
  let icon = PLAY, name = "Пуск";
  if (player.finished) {
    icon = AGAIN;
    name = "Сначала";
  }
  if (player.playing) {
    icon = PAUSE;
    name = "Пауза";
  }
  page.icon.innerHTML = icon;
  page.play.setAttribute("aria-label", name);
  page.play.title = name;
  page.play.disabled = !player.voices.length || state.model !== "ready";
}

function drawFaces(time) {
  const frame = Math.min(state.scene.frames - 1, Math.floor(time * RATE));
  [...page.faces.children].forEach((node, i) => {
    const box = state.scene.boxes[i][frame];
    node.hidden = !box;
    if (!box) return;
    const [left, top, width, height] = box.map((value) => `${value * 100}%`);
    Object.assign(node.style, { left, top, width, height });
  });
}

function drawTime(time) {
  const text = `${clock(time)} / ${clock(player.length)}`;
  if (page.time.textContent !== text) page.time.textContent = text;
  if (!dragging) page.line.value = time;
  page.line.style.setProperty("--now", player.length ? time / player.length : 0);
  const last = state.answers.at(-1);
  page.line.style.setProperty("--ready", last ? last.end / state.scene.frames : 0);
  const asked = Math.floor((time - 0.6) * RATE / 16) * 16;
  page.late.hidden = state.model !== "ready" || Boolean(state.problem) || asked < 16 || (last?.end ?? 0) >= Math.min(asked, state.scene.frames);
}

function drawLevels() {
  document.querySelectorAll(".level i").forEach((node, i) => {
    node.style.transform = `scaleX(${player.loud(i).toFixed(3)})`;
  });
}

function drawText(time) {
  const scene = state.scene;
  let moment = time;
  if (player.finished) moment += (performance.now() - state.ended) / 1000;
  let answer = null;
  for (const item of state.answers) {
    if (item.at > moment) break;
    answer = item;
  }
  const frame = time * RATE;
  const said = (scene.words ?? []).map((words) => {
    if (player.finished) return words;
    return words.filter((word) => word[1] <= frame);
  });
  const key = [answer?.end, said.map((words) => words.length), state.model, state.problem, page.check.clientWidth].join();
  if (key !== state.drawn) {
    state.drawn = key;
    const last = answer?.end === scene.frames;
    drawPeople(said, answer, last);
    drawCheck(said[state.chosen], answer, last);
  }
  drawCurrent(frame);
}

function drawPeople(said, answer, last) {
  [...page.people.children].forEach((node, i) => {
    const place = node.querySelector(".said");
    if (!answer) {
      place.replaceChildren();
      return;
    }
    const line = answer.people[i].vox;
    const words = [...line.words, ...line.draft];
    if (last && !words.length) {
      place.replaceChildren(make("span", "draft", "речи нет"));
      return;
    }
    const sure = line.words.length;
    let marks = words.map((_, k) => (k < sure ? "" : "draft"));
    if (said[i]) marks = compare(said[i], line, answer.end, last).marks;
    const parts = [];
    let kind = null;
    words.forEach((word, k) => {
      if (marks[k] === kind && kind !== "wrong") {
        parts.at(-1).textContent += ` ${word[0]}`;
        return;
      }
      if (parts.length) parts.push(document.createTextNode(" "));
      kind = marks[k];
      parts.push(make("span", kind, word[0]));
    });
    place.replaceChildren(...parts);
    place.scrollTop = place.scrollHeight;
  });
}

function hint(text) {
  const node = make("p", "empty", text);
  page.score.replaceChildren();
  page.check.replaceChildren(node);
  return node;
}

function drawScore(parts) {
  page.score.replaceChildren(make("span", "tag", number(state.chosen)), ...parts.map(([kind, name, count, unit]) => {
    const part = make("span", kind, `${name} `);
    part.append(make("b", "", String(count)), ` ${unit}`);
    return part;
  }));
}

// Сообщение вместо сверки, пока сверять нечего.
function drawHint() {
  if (state.problem) {
    const node = hint(state.problem);
    if (state.model !== "ready") return true;
    const button = make("button", "again", "Повторить");
    button.type = "button";
    button.addEventListener("click", () => {
      state.drawn = "";
      compute(0);
    });
    node.append(" ", button);
    return true;
  }
  if (state.model === "loading") {
    hint("Модель загружается");
    return true;
  }
  if (!player.playing && player.time === 0) {
    hint("Нажмите пуск или ").append(make("kbd", "", "Пробел"));
    return true;
  }
  return false;
}

function drawCheck(source, answer, last) {
  state.cells.clear();
  state.current = -1;
  if (drawHint()) return;
  const blank = { words: [], draft: [] };
  const person = answer ? answer.people[state.chosen] : { base: blank, vox: blank };
  const frame = answer?.end ?? 0;
  let rows, items;
  if (source) {
    const others = state.scene.words.map((words, i) => (i === state.chosen ? [] : words));
    const base = compare(source, person.base, frame, last, others);
    const ours = compare(source, person.vox, frame, last, others);
    items = columns(source, [base, ours]);
    rows = [["source", "Оригинал"], ["base", "Без VoxLens"], ["ours", "VoxLens"]];
    const unit = (count) => plural(count, "ошибка", "ошибки", "ошибок");
    drawScore([["base", "Без VoxLens", base.errors, unit(base.errors)], ["ours", "VoxLens", ours.errors, unit(ours.errors)]]);
  } else {
    const base = [...person.base.words, ...person.base.draft];
    const ours = compare(base, person.vox, frame, true);
    if (last && !base.length && !person.vox.words.length) {
      hint(`У человека ${number(state.chosen)} обе модели не нашли речи`);
      return;
    }
    items = columns(base, [ours]);
    rows = [["base", "Без VoxLens"], ["ours", "VoxLens"]];
    drawScore([["base", "Ответы расходятся в", ours.errors, plural(ours.errors, "слове", "словах", "словах")]]);
  }
  const style = getComputedStyle(page.check);
  setFont(`500 ${style.fontSize} Golos`);
  const room = page.check.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight)
    - parseFloat(style.getPropertyValue("--label")) - 24;
  const groups = lines(items, room, 10, 32);
  if (!groups.length) groups.push([]);
  const follow = page.check.scrollTop > lowest() - 60;
  page.check.replaceChildren(...groups.map((group) => table(group, rows, !source)));
  if (follow) page.check.scrollTop = lowest();
}

// Прокрутка, при которой последняя строка видна целиком, а первая не обрезана сверху.
function lowest() {
  const nodes = [...page.check.children];
  if (!nodes.length) return 0;
  const hidden = nodes.at(-1).offsetTop + nodes.at(-1).offsetHeight - page.check.clientHeight;
  return nodes.find((node) => node.offsetTop >= hidden)?.offsetTop ?? 0;
}

function table(items, rows, free) {
  const node = make("table");
  rows.forEach(([name, title], k) => {
    const row = make("tr", name);
    const head = make("th", "", title);
    head.scope = "row";
    row.append(head);
    for (const item of items) row.append(cell(item, k, free));
    row.append(make("td"));
    node.append(row);
  });
  return node;
}

// В своём видео оригинала нет, поэтому отмечаются только расхождения двух моделей.
function cell(item, k, free) {
  let text = item.word ? item.word[0] : "", kind = "", from = null;
  if (k > 0) ({ text, kind, from } = item.cells[k - 1]);
  if (free && (kind === "wrong" || kind === "lost" || !item.word || item.cells[0].kind === "wrong" || item.cells[0].kind === "lost")) {
    text = kind === "lost" ? "" : text;
    kind = text ? "differs" : "";
  }
  const node = make("td");
  if (from !== null) node.append(make("b", "from", number(from)));
  if (kind) node.append(make("span", kind, text));
  else node.textContent = text;
  if (item.word) {
    node.dataset.time = item.time;
    if (!state.cells.has(item.time)) state.cells.set(item.time, { last: item.word[2], nodes: [] });
    state.cells.get(item.time).nodes.push(node);
  }
  return node;
}

function drawCurrent(frame) {
  let current = -1;
  if (player.playing) {
    for (const [time, { last }] of state.cells) if (time <= frame && frame < last + 3) current = time;
  }
  if (current === state.current) return;
  state.cells.get(state.current)?.nodes.forEach((node) => node.classList.remove("now"));
  state.cells.get(current)?.nodes.forEach((node) => node.classList.add("now"));
  state.current = current;
}

let playing = false;

function draw() {
  requestAnimationFrame(draw);
  if (!state.scene) return;
  player.tick();
  if (player.playing !== playing) {
    playing = player.playing;
    if (player.finished) state.ended = performance.now();
    state.drawn = "";
    drawButton();
  }
  const time = player.time;
  drawFaces(time);
  drawTime(time);
  drawLevels();
  drawText(time);
}

// Своё видео

function notice(text, share, actions) {
  page.notice.hidden = false;
  page.notice.querySelector(".text").textContent = text;
  page.notice.querySelector(".bar").hidden = share === null;
  if (share !== null) page.notice.querySelector(".bar i").style.transform = `scaleX(${share})`;
  const names = [...page.notice.querySelectorAll("button")].map((node) => node.textContent).join();
  if (names === actions.map(([name]) => name).join()) return;
  page.notice.querySelector(".actions").replaceChildren(...actions.map(([name, act]) => {
    const button = make("button", "", name);
    button.type = "button";
    button.addEventListener("click", act);
    return button;
  }));
}

function emptyPlayer() {
  page.squeeze.hidden = true;
  page.line.disabled = true;
  document.body.classList.add("empty-stage");
  notice("Откройте видео с английской речью", null, [["Выбрать файл", () => page.file.click()]]);
  hint("До 5 человек в кадре. Обрабатывается первая минута записи.");
}

function closeNotice() {
  stopTask();
  page.notice.hidden = true;
  document.body.classList.remove("busy");
  if (!state.scene) emptyPlayer();
}

function stopTask() {
  const task = state.task;
  state.task = null;
  if (!task) return;
  task.stop.abort();
  if (task.id) fetch(`api/own/${task.id}`, { method: "DELETE" }).catch(() => {});
}

async function openFile(file) {
  if (!file) return;
  stopTask();
  player.pause();
  const task = { id: null, stop: new AbortController() };
  state.task = task;
  document.body.classList.add("busy");
  const cancel = [["Отмена", closeNotice]];
  notice("Читаю видео", 0, cancel);
  try {
    if (file.size > 500 * 2 ** 20) throw new Error("Файл больше 500 МБ.");
    task.id = (await ask("api/own", { method: "POST", body: file, signal: task.stop.signal })).id;
    for (;;) {
      if (state.task !== task) return;
      const answer = await ask(`api/own/${task.id}`);
      if (state.task !== task) return;
      if (answer.state === "failed") throw new Error(answer.message);
      if (answer.state === "ready") break;
      notice(`${answer.message}, ${Math.round(answer.share * 100)} %`, answer.share, cancel);
      await new Promise((done) => setTimeout(done, 200));
    }
    state.scenes = state.scenes.filter((scene) => !scene.own);
    state.scenes.push({ id: task.id, title: file.name, own: true });
    state.task = null;
    await openScene(task.id);
  } catch (problem) {
    if (state.task !== task) return;
    task.id = null;
    notice(problem.message, null, [["Выбрать другой файл", () => page.file.click()], ["Закрыть", closeNotice]]);
  }
}

// Управление

function toggle() {
  if (page.play.disabled) return;
  if (player.playing) {
    player.pause();
    return;
  }
  if (player.finished) seek(0);
  player.play();
}

function mute() {
  player.setMuted(!player.muted);
  const name = player.muted ? "Включить звук" : "Выключить звук";
  page.sound.title = name;
  page.sound.setAttribute("aria-label", name);
  page.sound.setAttribute("aria-pressed", String(player.muted));
}

let dragging = false;
page.line.addEventListener("pointerdown", () => { dragging = true; });
page.line.addEventListener("input", () => seek(Number(page.line.value)));
page.line.addEventListener("change", () => { dragging = false; });
addEventListener("pointerup", () => {
  dragging = false;
  setTimeout(() => {
    if (document.activeElement !== page.check) document.activeElement?.blur();
  });
});
page.play.addEventListener("click", toggle);
page.stage.addEventListener("click", (event) => {
  if (!event.target.closest(".notice")) toggle();
});
page.toggle.addEventListener("change", () => {
  document.body.classList.toggle("squeezed", page.toggle.checked);
  remember();
});
page.check.addEventListener("click", (event) => {
  const node = event.target.closest("[data-time]");
  if (node && !getSelection().toString()) seek(Math.max(0, Number(node.dataset.time) / RATE - 0.15));
});
page.sound.addEventListener("click", mute);
page.wide.addEventListener("click", () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen();
});
page.open.addEventListener("click", () => page.file.click());
page.file.addEventListener("change", () => {
  openFile(page.file.files[0]);
  page.file.value = "";
});

addEventListener("keydown", (event) => {
  if (event.ctrlKey || event.metaKey || event.altKey || !state.scene) return;
  const control = event.target.closest("button, input");
  if (event.code === "Space" && !control) {
    event.preventDefault();
    if (!event.repeat) toggle();
  }
  const digit = event.code.match(/^(?:Digit|Numpad)([1-9])$/);
  if (digit) choose(Number(digit[1]) - 1);
  if (event.code === "KeyM" && !event.repeat) mute();
  if (event.code === "ArrowLeft" && !control) seek(player.time - 2);
  if (event.code === "ArrowRight" && !control) seek(player.time + 2);
});

let depth = 0;
const carries = (event) => [...(event.dataTransfer?.types ?? [])].includes("Files");
addEventListener("dragenter", (event) => {
  if (!carries(event)) return;
  depth += 1;
  page.drop.hidden = false;
});
addEventListener("dragover", (event) => {
  if (carries(event)) event.preventDefault();
});
addEventListener("dragleave", (event) => {
  if (!carries(event)) return;
  depth -= 1;
  if (depth <= 0) page.drop.hidden = true;
});
addEventListener("drop", (event) => {
  if (!carries(event)) return;
  event.preventDefault();
  depth = 0;
  page.drop.hidden = true;
  openFile(event.dataTransfer.files[0]);
});

new ResizeObserver(place).observe(page.stage);

// Сцена и человек из адреса: #quiet/2
function address() {
  const [id, person] = location.hash.slice(1).split("/");
  return { scene: state.scenes.find((scene) => scene.id === id), person: Number(person) - 1 };
}

addEventListener("hashchange", () => {
  const { scene, person } = address();
  if (!scene) return;
  if (scene.id === state.scene?.id) choose(person);
  else switchScene(scene.id, person);
});

async function begin() {
  await Promise.all([document.fonts.load("500 17px Golos", "aя"), document.fonts.load("400 16px Golos", "aя")]);
  try {
    state.scenes = await ask("api/scenes");
    const { scene, person } = address();
    waitModel();
    draw();
    if (!state.scenes.length) {
      emptyPlayer();
      return;
    }
    if (scene) await openScene(scene.id, person);
    else await openScene(state.scenes[0].id);
  } catch (problem) {
    hint(problem.message);
  }
}

begin();
