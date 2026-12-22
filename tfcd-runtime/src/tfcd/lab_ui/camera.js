// A local video lease. Revoking a pending request also covers a late permission
// response and a video.play() that has not settled yet.
export const CAMERA_MS = 120000;
function release(stream) {
  for (const track of stream?.getTracks() ?? []) track.stop();
}
export class CameraFeed {
  constructor(video, page, onEnd, timers = globalThis) {
    this.video = video;
    this.page = page;
    this.onEnd = onEnd;
    this.timers = timers;
    this.serial = 0;
    this.pending = false;
    this.stream = null;
    this.id = null;
  }
  close(notify = false) {
    const active = this.pending || this.stream !== null;
    const held = this.stream;
    ++this.serial;
    this.pending = false;
    this.stream = null;
    if (this.id !== null) this.timers.clearTimeout(this.id);
    this.id = null;
    this.video.srcObject = null;
    release(held);
    if (notify && active) this.onEnd();
  }
  async open(media) {
    if (this.pending || this.stream || this.page.hidden) return null;
    const tag = ++this.serial;
    this.pending = true;
    const end = () => {
      if (tag === this.serial) this.close(true);
    };
    try {
      const stream = await media.getUserMedia({
        video: { width: { ideal: 480 }, height: { ideal: 270 }, frameRate: { ideal: 25, max: 25 } },
        audio: false,
      });
      if (tag !== this.serial) {
        release(stream);
        return null;
      }
      this.stream = stream;
      const tracks = stream.getVideoTracks();
      if (!tracks.length || tracks.some((t) => t.readyState === "ended") || this.page.hidden) {
        end();
        return null;
      }
      for (const t of tracks) t.addEventListener("ended", end, { once: true });
      this.id = this.timers.setTimeout(end, CAMERA_MS);
      this.video.srcObject = stream;
      await this.video.play();
      if (tag !== this.serial) return null;
      if (this.page.hidden) {
        end();
        return null;
      }
      this.pending = false;
      return stream;
    } catch (e) {
      if (tag !== this.serial) return null;
      this.close();
      throw e;
    }
  }
}
