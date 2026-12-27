// Звук, картинка и общее время. Время ведёт звуковая карта, оба видео подстраиваются под неё.
const RATE = 25;

export class Player {
  constructor(clear, weak) {
    this.videos = [clear, weak];
    this.context = new AudioContext({ latencyHint: "interactive" });
    this.output = this.context.createGain();
    this.output.gain.value = 0.32;
    this.output.connect(this.context.destination);
    this.muted = false;
    this.voices = [];
    this.levels = [];
    this.solo = null;
    this.playing = false;
    this.position = 0;
    this.length = 0;
    this.began = 0;
    this.order = 0;
  }

  // Загружает видео и дорожки. Возвращает false, если за это время выбрали другую сцену.
  async load(scene) {
    this.pause();
    const order = ++this.order;
    this.voices = [];
    this.position = 0;
    this.solo = null;
    this.levels = [...scene.levels];
    this.length = scene.frames / RATE;
    const names = scene.own ? ["clear.mp4"] : ["clear.mp4", "weak.mp4"];
    this.videos.forEach((video, i) => {
      video.poster = scene.own || i ? "" : `media/${scene.id}/poster.jpg`;
      if (names[i]) video.src = `media/${scene.id}/${names[i]}`;
      else video.removeAttribute("src");
      video.load();
    });
    const buffers = await Promise.all(scene.levels.map((_, i) => this.sound(`media/${scene.id}/voice${i + 1}.wav`)));
    if (order !== this.order) return false;
    this.voices = buffers.map((buffer) => {
      const gain = this.context.createGain();
      gain.connect(this.output);
      return { buffer, gain, source: null, loudness: loudness(buffer, scene.frames) };
    });
    this.mix(0);
    return true;
  }

  async sound(path) {
    const answer = await fetch(path);
    if (!answer.ok) throw new Error("Не удалось загрузить звук сцены.");
    return this.context.decodeAudioData(await answer.arrayBuffer());
  }

  get time() {
    if (!this.playing) return this.position;
    const passed = this.context.currentTime - this.began - (this.context.outputLatency || 0);
    return Math.min(this.length, this.position + Math.max(0, passed));
  }

  get finished() {
    return !this.playing && this.length > 0 && this.position >= this.length - 0.01;
  }

  async play() {
    if (this.playing || !this.voices.length) return;
    if (this.finished) this.position = 0;
    await this.context.resume();
    this.start();
  }

  start() {
    this.began = this.context.currentTime + 0.05;
    for (const voice of this.voices) {
      voice.source = this.context.createBufferSource();
      voice.source.buffer = voice.buffer;
      voice.source.connect(voice.gain);
      voice.source.start(this.began, this.position);
    }
    this.playing = true;
    for (const video of this.videos) {
      if (!video.src) continue;
      video.currentTime = this.position;
      video.play().catch(() => {});
    }
  }

  stop() {
    for (const voice of this.voices) {
      if (voice.source) voice.source.stop();
      voice.source = null;
    }
    this.playing = false;
  }

  pause() {
    if (!this.playing) return;
    this.position = this.time;
    this.stop();
    for (const video of this.videos) {
      video.pause();
      if (video.src) video.currentTime = this.position;
    }
  }

  seek(time) {
    const playing = this.playing;
    if (playing) this.stop();
    this.position = Math.min(this.length, Math.max(0, time));
    if (playing && this.position < this.length) {
      this.start();
      return;
    }
    for (const video of this.videos) {
      video.pause();
      if (video.src) video.currentTime = Math.min(this.position, this.length - 0.04);
    }
  }

  // Вызывается на каждом кадре экрана.
  tick() {
    if (!this.playing) return;
    const time = this.time;
    if (time >= this.length) {
      this.stop();
      this.position = this.length;
      for (const video of this.videos) video.pause();
      return;
    }
    for (const video of this.videos) {
      if (!video.src || video.seeking || video.readyState < 2) continue;
      const gap = video.currentTime - time;
      if (Math.abs(gap) > 0.25) video.currentTime = time;
      else if (Math.abs(gap) > 0.03) video.playbackRate = gap > 0 ? 0.94 : 1.06;
      else video.playbackRate = 1;
    }
  }

  setLevel(index, level) {
    this.levels[index] = level;
    this.mix(0.02);
  }

  setSolo(index) {
    this.solo = index;
    this.mix(0.05);
  }

  // Без звука время и субтитры идут как обычно.
  setMuted(muted) {
    this.muted = muted;
    this.output.gain.value = muted ? 0 : 0.32;
  }

  // Когда слушаем одного, он звучит в полную громкость, даже если ползунок опущен.
  mix(ramp) {
    const now = this.context.currentTime;
    this.voices.forEach((voice, i) => {
      let value = 10 ** (this.levels[i] / 20);
      if (this.solo !== null) value = this.solo === i ? 1 : 0;
      voice.gain.gain.cancelScheduledValues(now);
      voice.gain.gain.setValueAtTime(voice.gain.gain.value, now);
      voice.gain.gain.linearRampToValueAtTime(value, now + ramp);
    });
  }

  // Громкость голоса с учётом ползунка: 0 тишина, 1 громкая речь.
  loud(index) {
    const voice = this.voices[index];
    if (!voice || !this.playing) return 0;
    const value = voice.loudness[Math.min(voice.loudness.length - 1, Math.floor(this.time * RATE))];
    return Math.min(1, Math.max(0, (value + this.levels[index] + 34) / 38));
  }
}

function loudness(buffer, frames) {
  const data = buffer.getChannelData(0);
  const size = buffer.sampleRate / RATE;
  const power = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    let sum = 0;
    for (let k = Math.round(i * size); k < Math.min(data.length, Math.round((i + 1) * size)); k++) sum += data[k] * data[k];
    power[i] = 10 * Math.log10(sum / size + 1e-9);
  }
  const top = [...power].sort((a, b) => a - b)[Math.floor(frames * 0.95)];
  return power.map((value) => value - top);
}
