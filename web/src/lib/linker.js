// Same algorithm as hinglish_sql/linker.py. web/test/crosslang.test.js runs
// it on every question in the dataset and compares with the Python hints.

const DB_TEXT_COLUMNS = ["customers.name", "customers.area", "suppliers.name"];

const MONTHS = {
  january: 1, janvari: 1, jan: 1,
  february: 2, farvari: 2, feb: 2,
  march: 3, mar: 3,
  april: 4, aprail: 4, apr: 4,
  june: 6, joon: 6, jun: 6,
  july: 7, julai: 7, jul: 7,
  august: 8, agast: 8, aug: 8,
  september: 9, sitambar: 9, sept: 9, sep: 9,
  october: 10, aktubar: 10, oct: 10,
  november: 11, navambar: 11, nov: 11,
  december: 12, disambar: 12, dec: 12,
};

const RELATIVE = {
  aaj: "today", today: "today",
  kal: "yesterday", yesterday: "yesterday",
  parso: "day_before", parson: "day_before",
  "is hafte": "this_week", "iss hafte": "this_week", "this week": "this_week",
  "pichle hafte": "last_week", "pichhle hafte": "last_week", "last week": "last_week",
  "is mahine": "this_month", "iss mahine": "this_month", "this month": "this_month",
  "pichle mahine": "last_month", "pichhle mahine": "last_month", "last month": "last_month",
  "is saal": "this_year", "iss saal": "this_year", "this year": "this_year",
  "pichle saal": "last_year", "pichhle saal": "last_year", "last year": "last_year",
};

const WEAK_NUMBER_WORDS = new Set(["ek", "do", "che", "nau"]);

const isDigits = (s) => /^[0-9]+$/.test(s);

// Dates are plain {y, m, d} objects handled in UTC to avoid time zones.
const toDate = (y, m, d) => new Date(Date.UTC(y, m - 1, d));
const iso = (date) => date.toISOString().slice(0, 10);
const addDays = (date, n) => new Date(date.getTime() + n * 86400000);
const daysInMonth = (y, m) => new Date(Date.UTC(y, m, 0)).getUTCDate();

function monthRange(y, m) {
  return [toDate(y, m, 1), toDate(y, m, daysInMonth(y, m))];
}

function relativeRange(kind, ref) {
  const y = ref.getUTCFullYear();
  const m = ref.getUTCMonth() + 1;
  if (kind === "today") return [ref, ref];
  if (kind === "yesterday") return [addDays(ref, -1), addDays(ref, -1)];
  if (kind === "day_before") return [addDays(ref, -2), addDays(ref, -2)];
  const weekday = (ref.getUTCDay() + 6) % 7; // Monday = 0, as in Python
  const monday = addDays(ref, -weekday);
  if (kind === "this_week") return [monday, ref];
  if (kind === "last_week") return [addDays(monday, -7), addDays(monday, -1)];
  if (kind === "this_month") return [toDate(y, m, 1), ref];
  if (kind === "last_month") {
    const prev = addDays(toDate(y, m, 1), -1);
    return monthRange(prev.getUTCFullYear(), prev.getUTCMonth() + 1);
  }
  if (kind === "this_year") return [toDate(y, 1, 1), toDate(y, 12, 31)];
  if (kind === "last_year") return [toDate(y - 1, 1, 1), toDate(y - 1, 12, 31)];
  throw new Error(kind);
}

const monthYear = (month, ref) =>
  month <= ref.getUTCMonth() + 1 ? ref.getUTCFullYear() : ref.getUTCFullYear() - 1;

export function normalize(text) {
  text = text.toLowerCase();
  text = text.replace(/(?<=\d),(?=\d)/g, "");
  text = text.replace(/[^a-z0-9]+/g, " ");
  return text.split(" ").filter(Boolean).join(" ");
}

export function hintText(link) {
  if (link.kind === "value") {
    return `-- '${link.surface}' refers to the value '${link.value}' (${link.columns.join(", ")})`;
  }
  if (link.kind === "date") {
    if (link.value === link.end) return `-- '${link.surface}' means the date '${link.value}'`;
    return `-- '${link.surface}' means dates from '${link.value}' to '${link.end}'`;
  }
  return `-- '${link.surface}' means the number ${link.value}`;
}

export class Linker {
  // links: parsed data/value_links.json. db: optional sql.js Database.
  constructor(links, db = null) {
    const [ry, rm, rd] = links.reference_date.split("-").map(Number);
    this.referenceDate = toDate(ry, rm, rd);
    this.numbers = links.numbers;
    this.multipliers = links.multipliers;
    this.aliases = new Map();
    for (const entry of links.values) {
      for (const alias of entry.aliases) this.addAlias(alias, entry.value, entry.columns);
    }
    if (db) this.addDatabaseValues(db);
  }

  addAlias(alias, value, columns) {
    const key = normalize(alias);
    if (!key) return;
    const old = this.aliases.get(key);
    if (old) {
      if (old.value === value) {
        old.columns = [...new Set([...old.columns, ...columns])];
      }
      return;
    }
    this.aliases.set(key, { value, columns: [...columns] });
  }

  addDatabaseValues(db) {
    for (const col of DB_TEXT_COLUMNS) {
      const [table, column] = col.split(".");
      const res = db.exec(`SELECT DISTINCT ${column} FROM ${table}`);
      for (const [value] of res.length ? res[0].values : []) {
        if (typeof value === "string") this.addAlias(value, value, [col]);
      }
    }
  }

  numberOf(word) {
    return Object.hasOwn(this.numbers, word) ? this.numbers[word] : undefined;
  }

  link(question) {
    const tokens = normalize(question).split(" ").filter(Boolean);
    const used = tokens.map(() => false);
    const links = [];
    const ref = this.referenceDate;

    const take = (i, j) => {
      for (let k = i; k < j; k++) used[k] = true;
      return tokens.slice(i, j).join(" ");
    };
    const free = (i, j) => j <= tokens.length && !used.slice(i, j).some(Boolean);
    const dateLink = (i, surface, start, end) =>
      links.push([i, { surface, kind: "date", value: iso(start), end: iso(end), columns: [] }]);

    // 1. "12 november": a single date.
    for (let i = 0; i < tokens.length - 1; i++) {
      if (free(i, i + 2) && isDigits(tokens[i]) && Object.hasOwn(MONTHS, tokens[i + 1])) {
        const day = parseInt(tokens[i], 10);
        const month = MONTHS[tokens[i + 1]];
        const year = monthYear(month, ref);
        if (day >= 1 && day <= daysInMonth(year, month)) {
          const d = toDate(year, month, day);
          dateLink(i, take(i, i + 2), d, d);
        }
      }
    }

    // 2. "pichle 7 din", "last 30 days".
    for (let i = 0; i < tokens.length - 2; i++) {
      if (!free(i, i + 3)) continue;
      const [first, num, unit] = tokens.slice(i, i + 3);
      if (["pichle", "pichhle", "last"].includes(first) && ["din", "dino", "days"].includes(unit)) {
        const n = isDigits(num) ? parseInt(num, 10) : this.numberOf(num);
        if (n) dateLink(i, take(i, i + 3), addDays(ref, -(n - 1)), ref);
      }
    }

    // 3. Aliases and relative dates, longest phrase first.
    const phrases = new Map();
    for (const [alias, info] of this.aliases) phrases.set(alias, ["value", info.value, info.columns]);
    for (const [phrase, kind] of Object.entries(RELATIVE)) phrases.set(phrase, ["relative", kind]);
    for (const [name, month] of Object.entries(MONTHS)) {
      if (!phrases.has(name)) phrases.set(name, ["month", month]);
    }
    let maxLen = 0;
    for (const p of phrases.keys()) maxLen = Math.max(maxLen, p.split(" ").length);
    for (let size = maxLen; size > 0; size--) {
      for (let i = 0; i + size <= tokens.length; i++) {
        if (!free(i, i + size)) continue;
        const info = phrases.get(tokens.slice(i, i + size).join(" "));
        if (!info) continue;
        if (info[0] === "value") {
          links.push([i, { surface: take(i, i + size), kind: "value", value: info[1], columns: info[2] }]);
        } else if (info[0] === "relative") {
          const [start, end] = relativeRange(info[1], ref);
          dateLink(i, take(i, i + size), start, end);
        } else {
          const [start, end] = monthRange(monthYear(info[1], ref), info[1]);
          dateLink(i, take(i, i + size), start, end);
        }
      }
    }

    // 4. Years: "2025".
    tokens.forEach((tok, i) => {
      if (!used[i] && /^20\d\d$/.test(tok)) {
        links.push([i, { surface: take(i, i + 1), kind: "date", value: `${tok}-01-01`, end: `${tok}-12-31`, columns: [] }]);
      }
    });

    // 5. Numbers: "do hazaar", "5 hazaar", "paanch sau".
    tokens.forEach((tok, i) => {
      if (used[i]) return;
      const base = isDigits(tok) ? parseInt(tok, 10) : this.numberOf(tok);
      if (base === undefined) return;
      const next = i + 1 < tokens.length ? tokens[i + 1] : null;
      if (next !== null && Object.hasOwn(this.multipliers, next) && !used[i + 1]) {
        links.push([i, { surface: take(i, i + 2), kind: "number", value: String(base * this.multipliers[next]), columns: [] }]);
      } else if (!isDigits(tok) && !WEAK_NUMBER_WORDS.has(tok)) {
        links.push([i, { surface: take(i, i + 1), kind: "number", value: String(base), columns: [] }]);
      }
    });

    links.sort((a, b) => a[0] - b[0]);
    return links.map(([, link]) => link);
  }

  hints(question) {
    return this.link(question).map(hintText);
  }
}
