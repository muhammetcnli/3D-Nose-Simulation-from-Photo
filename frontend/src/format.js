// Türkçe sayı biçimi: ondalık ayracı virgül, eksi işareti "−".
const nf1 = new Intl.NumberFormat("tr-TR", { maximumFractionDigits: 1, minimumFractionDigits: 1 });
const nf0 = new Intl.NumberFormat("tr-TR", { maximumFractionDigits: 1 });

export function normUnit(u) {
  if (!u) return "";
  const s = String(u).toLowerCase();
  if (s === "deg" || s === "derece" || s === "°") return "°";
  return u;
}

export function fmtValue(v, unit) {
  const u = normUnit(unit);
  const sign = v > 0 ? "+" : v < 0 ? "−" : "";
  const num = nf0.format(Math.abs(v));
  if (u === "°") return `${sign}${num}°`;
  if (u === "%") return `${sign}%${num}`;
  return u ? `${sign}${num} ${u}` : `${sign}${num}`;
}

export function fmtSeconds(s) {
  return `${nf1.format(s)} sn`;
}

export function fmtNumber(v, digits = 1) {
  return new Intl.NumberFormat("tr-TR", { maximumFractionDigits: digits }).format(v);
}
