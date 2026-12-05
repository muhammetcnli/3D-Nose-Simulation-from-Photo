// Geri al yığını: kaydırıcı bırakıldığında değerlerin kopyası eklenir.
const same = (a, b) => Object.keys({ ...a, ...b }).every((k) => (a[k] || 0) === (b[k] || 0));

export class History {
  constructor(initial) {
    this.stack = [{ ...initial }];
  }
  get current() { return this.stack[this.stack.length - 1]; }
  get canUndo() { return this.stack.length > 1; }
  push(state) {
    if (!same(state, this.current)) this.stack.push({ ...state });
  }
  undo() {
    if (!this.canUndo) return null;
    this.stack.pop();
    return { ...this.current };
  }
}

export const isZero = (values) => Object.values(values).every((v) => !v);
