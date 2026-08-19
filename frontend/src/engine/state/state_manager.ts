import { RingBuffer } from './ring_buffer';

export class StateManager<T> {
  private history: RingBuffer<T>;
  private isPlaying: boolean = false;
  private animationFrameId: number | null = null;
  private stepFn: (state: T, dt: number) => T;

  constructor(initialState: T, stepFn: (state: T, dt: number) => T, historySize: number = 500) {
    this.history = new RingBuffer<T>(historySize);
    this.history.push(initialState);
    this.stepFn = stepFn;
  }

  public play(onUpdate: (state: T) => void) {
    if (this.isPlaying) return;
    this.isPlaying = true;
    
    let lastTime = performance.now();
    const loop = (time: number) => {
      if (!this.isPlaying) return;
      
      const dt = Math.min((time - lastTime) / 1000, 0.1); // cap dt at 0.1s
      lastTime = time;

      const currentState = this.history.getLatest();
      if (currentState) {
        const nextState = this.stepFn(currentState, dt);
        this.history.push(nextState);
        onUpdate(nextState);
      }

      this.animationFrameId = requestAnimationFrame(loop);
    };

    this.animationFrameId = requestAnimationFrame(loop);
  }

  public pause() {
    this.isPlaying = false;
    if (this.animationFrameId !== null) {
      cancelAnimationFrame(this.animationFrameId);
      this.animationFrameId = null;
    }
  }

  public getState(framesAgo: number = 0): T | undefined {
    const size = this.history.size();
    if (size === 0) return undefined;
    const targetIdx = size - 1 - framesAgo;
    return this.history.get(targetIdx);
  }
  
  public reset(state: T) {
    this.pause();
    this.history.clear();
    this.history.push(state);
  }
}
