// Сверка слов. Слово приходит как [текст, первый кадр, последний кадр, ключ], сравниваются только ключи:
// у ten и 10 ключ общий, um и uh имеют пустой ключ и ошибкой не считаются.
const TEXT = 0, FIRST = 1, LAST = 2, KEY = 3;
const PAIR = 1, SKIP = 2, EXTRA = 3, TWO_TO_ONE = 4, ONE_TO_TWO = 5;

function price(word) {
  return word[KEY] ? 1 : 0;
}

function solid(...words) {
  return words.map((word) => word[KEY]).join("").replaceAll(" ", "");
}

// Сами слова и соседние пары слитно: middle man равно middleman.
function spelling(words) {
  const single = words.map((word) => solid(word));
  const double = words.map((word, i) => (i ? solid(words[i - 1], word) : null));
  return { single, double };
}

function apart(first, second) {
  const gap = Math.abs(first[FIRST] + first[LAST] - second[FIRST] - second[LAST]) / 2;
  return Math.min(125, gap) / 125000;
}

// Кратчайший путь правок между оригиналом и ответом. При равном числе правок выбираются близкие по времени пары.
// Слова оригинала после must могут остаться без пары: модель до них ещё не дошла.
export function align(source, words, must = source.length) {
  const n = source.length, m = words.length, wide = m + 1;
  const left = spelling(source), right = spelling(words);
  const cost = new Float64Array((n + 1) * wide);
  const from = new Uint8Array((n + 1) * wide);
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= m; j++) {
      if (!i && !j) continue;
      const place = i * wide + j;
      let best = Infinity, step = 0;
      if (i && j) {
        const near = apart(source[i - 1], words[j - 1]);
        const value = cost[place - wide - 1] + near + (left.single[i - 1] === right.single[j - 1] ? 0 : 1);
        best = value;
        step = PAIR;
        if (i > 1 && left.double[i - 1] === right.single[j - 1] && cost[place - 2 * wide - 1] + near < best) {
          best = cost[place - 2 * wide - 1] + near;
          step = TWO_TO_ONE;
        }
        if (j > 1 && left.single[i - 1] === right.double[j - 1] && cost[place - wide - 2] + near < best) {
          best = cost[place - wide - 2] + near;
          step = ONE_TO_TWO;
        }
      }
      if (i) {
        const value = cost[place - wide] + price(source[i - 1]) + 0.0015;
        if (value < best) {
          best = value;
          step = SKIP;
        }
      }
      if (j) {
        const value = cost[place - 1] + price(words[j - 1]) + 0.0015;
        if (value < best) {
          best = value;
          step = EXTRA;
        }
      }
      cost[place] = best;
      from[place] = step;
    }
  }
  let i = Math.min(must, n);
  for (let k = i + 1; k <= n; k++) {
    if (cost[k * wide + m] < cost[i * wide + m]) i = k;
  }
  let j = m;
  const pairs = [];
  while (i || j) {
    const step = from[i * wide + j];
    let di = 1, dj = 1;
    if (step === EXTRA) di = 0;
    if (step === SKIP) dj = 0;
    if (step === TWO_TO_ONE) di = 2;
    if (step === ONE_TO_TWO) dj = 2;
    const same = step > EXTRA || (step === PAIR && left.single[i - 1] === right.single[j - 1]);
    pairs.push({ source: [i - di, i], words: [j - dj, j], right: same });
    i -= di;
    j -= dj;
  }
  return pairs.reverse();
}

// Чьи это слова на самом деле. Одно слово может совпасть случайно, поэтому нужны два подряд,
// сказанные другим человеком в это же время.
function owners(words, others) {
  const result = Array(words.length).fill(null);
  const same = (first, second) => first[KEY] && first[KEY] === second[KEY] && Math.abs(first[FIRST] - second[FIRST]) < 40;
  others.forEach((source, person) => {
    for (let j = 0; j < words.length; j++) {
      for (let i = 0; i < source.length; i++) {
        let size = 0;
        while (j + size < words.length && i + size < source.length && same(words[j + size], source[i + size])) size++;
        if (size > 1) result.fill(person, j, j + size);
      }
    }
  });
  return result;
}

// Ответ модели, разложенный по словам оригинала: что стоит под каждым словом и что лишнее между ними.
// others содержит слова остальных людей, на месте выбранного человека пустой список.
export function compare(source, line, end, last, others = []) {
  const words = [...line.words, ...line.draft];
  const whose = owners(words, others);
  let named = null;
  const sure = line.words.length;
  let must = source.length;
  if (!last) must = source.filter((word) => word[LAST] < end - 75).length;
  const under = Array(source.length).fill(null);
  const between = Array.from({ length: source.length + 1 }, () => []);
  const marks = Array(words.length).fill("");
  let errors = 0;
  for (const pair of align(source, words, must)) {
    const [i, nextI] = pair.source;
    const [j, nextJ] = pair.words;
    if (j === nextJ) {
      const waits = i >= must && j >= sure;
      if (price(source[i]) && !waits) {
        under[i] = { text: "—", kind: "lost", from: null };
        errors++;
      }
      continue;
    }
    let kind = "";
    if (nextJ > sure) kind = "draft";
    else if (i === nextI && price(words[j])) kind = "wrong";
    else if (i !== nextI && !pair.right) kind = "wrong";
    if (kind === "wrong") errors++;
    marks.fill(kind, j, nextJ);
    const cell = { text: words.slice(j, nextJ).map((word) => word[TEXT]).join(" "), kind, from: null };
    if (whose[j] !== named) named = null;
    if (kind === "wrong" && whose[j] !== null && named === null) {
      cell.from = whose[j];
      named = whose[j];
    }
    if (i === nextI) between[i].push(cell);
    else under[i] = cell;
  }
  return { under, between, marks, errors };
}

const paper = document.createElement("canvas").getContext("2d");
const widths = new Map();
let current = "";

function wide(text) {
  if (!widths.has(text)) widths.set(text, paper.measureText(text).width);
  return widths.get(text);
}

export function setFont(font) {
  if (font === current) return;
  current = font;
  paper.font = font;
  widths.clear();
}

// Столбики: слово оригинала и под ним ответы моделей. rows[k] это результат compare.
export function columns(source, rows) {
  const result = [];
  const empty = { text: "", kind: "", from: null };
  for (let i = 0; i <= source.length; i++) {
    const extra = Math.max(...rows.map((row) => row.between[i].length));
    for (let k = 0; k < extra; k++) {
      const cells = rows.map((row) => row.between[i][k] || empty);
      result.push({ word: null, cells, time: null });
    }
    if (i < source.length) result.push({ word: source[i], cells: rows.map((row) => row.under[i] || empty), time: source[i][FIRST] });
  }
  return result;
}

// Перенос столбиков по строкам под ширину экрана. badge это место под номер человека перед словом.
export function lines(items, room, gap, badge) {
  const result = [];
  let line = [];
  let used = 0;
  for (const item of items) {
    const parts = item.cells.map((cell) => wide(cell.text) + (cell.from === null ? 0 : badge));
    const size = gap + Math.max(item.word ? wide(item.word[TEXT]) : 0, ...parts);
    if (line.length && used + size > room) {
      result.push(line);
      line = [];
      used = 0;
    }
    line.push(item);
    used += size;
  }
  if (line.length) result.push(line);
  return result;
}
