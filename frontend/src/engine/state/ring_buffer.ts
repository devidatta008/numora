export class RingBuffer<T> {
  private buffer: T[];
  private capacity: number;
  private head: number = 0;
  private tail: number = 0;
  private isFull: boolean = false;

  constructor(capacity: number) {
    this.capacity = capacity;
    this.buffer = new Array<T>(capacity);
  }

  public push(item: T) {
    this.buffer[this.head] = item;
    if (this.isFull) {
      this.tail = (this.tail + 1) % this.capacity;
    }
    this.head = (this.head + 1) % this.capacity;
    if (this.head === this.tail) {
      this.isFull = true;
    }
  }

  public get(index: number): T | undefined {
    if (index < 0 || index >= this.size()) return undefined;
    return this.buffer[(this.tail + index) % this.capacity];
  }

  public size(): number {
    if (this.isFull) return this.capacity;
    if (this.head >= this.tail) return this.head - this.tail;
    return this.capacity - this.tail + this.head;
  }

  public getLatest(): T | undefined {
    if (this.size() === 0) return undefined;
    const idx = (this.head - 1 + this.capacity) % this.capacity;
    return this.buffer[idx];
  }

  public clear() {
    this.head = 0;
    this.tail = 0;
    this.isFull = false;
  }
}
