// VideoChunkClient — consumes packed GOP chunks from /api/videos/<uuid>/chunks/<n>
// Chunk binary layout: "Z2YYCHK1" (8 bytes) + uint32 BE header length + JSON header + JPEG payload.
(function () {
    const MAGIC = 'Z2YYCHK1';

    function parseChunk(buffer) {
        const bytes = new Uint8Array(buffer);
        const view = new DataView(buffer);
        let offset = 0;
        let magic = '';
        for (let i = 0; i < 8; i++) magic += String.fromCharCode(bytes[i]);
        if (magic !== MAGIC) throw new Error('Invalid chunk magic: ' + magic);
        const headerLen = view.getUint32(8, false);
        const headerBytes = bytes.subarray(12, 12 + headerLen);
        const headerText = new TextDecoder('utf-8').decode(headerBytes);
        const header = JSON.parse(headerText);
        const payloadStart = 12 + headerLen;
        const frames = new Map();
        (header.frames || []).forEach(entry => {
            const slice = bytes.slice(payloadStart + entry.offset, payloadStart + entry.offset + entry.size);
            const blob = new Blob([slice], { type: 'image/jpeg' });
            frames.set(Number(entry.frame), blob);
        });
        return { header: header, frames: frames };
    }

    class VideoChunkClient {
        constructor(videoUuid, chunkSize) {
            this.videoUuid = videoUuid;
            this.chunkSize = Math.max(1, parseInt(chunkSize) || 16);
            this.cache = new Map();       // chunkIndex -> {header, frames, urls: Map}
            this.pending = new Map();     // chunkIndex -> Promise
            this.maxChunks = 24;
            this.hits = 0;
            this.misses = 0;
            this.lastError = null;
        }

        frameApiUrl(frameNumber) {
            return `/api/frame/${this.videoUuid}/${frameNumber}.jpg`;
        }

        chunkIndexFor(frameNumber) {
            return Math.floor(Number(frameNumber) / this.chunkSize);
        }

        _touch(index) {
            if (this.cache.has(index)) {
                const value = this.cache.get(index);
                this.cache.delete(index);
                this.cache.set(index, value);
            }
        }

        _evictIfNeeded() {
            while (this.cache.size > this.maxChunks) {
                const firstKey = this.cache.keys().next().value;
                const entry = this.cache.get(firstKey);
                if (entry && entry.urls) {
                    entry.urls.forEach(url => { try { URL.revokeObjectURL(url); } catch (e) {} });
                }
                this.cache.delete(firstKey);
            }
        }

        getChunk(index) {
            index = Math.max(0, parseInt(index) || 0);
            if (this.cache.has(index)) {
                this.hits++;
                this._touch(index);
                return Promise.resolve(this.cache.get(index));
            }
            if (this.pending.has(index)) return this.pending.get(index);
            this.misses++;
            const promise = fetch(`/api/videos/${this.videoUuid}/chunks/${index}`, {
                headers: { 'Accept': 'application/octet-stream' }
            }).then(response => {
                if (!response.ok) throw new Error('Chunk HTTP ' + response.status);
                return response.arrayBuffer();
            }).then(buffer => {
                const parsed = parseChunk(buffer);
                parsed.urls = new Map();
                this.cache.set(index, parsed);
                this._evictIfNeeded();
                this.pending.delete(index);
                this._updateBadge();
                return parsed;
            }).catch(err => {
                this.pending.delete(index);
                this.lastError = err;
                this._updateBadge();
                throw err;
            });
            this.pending.set(index, promise);
            if (typeof window.onChunkRequest === 'function') window.onChunkRequest(index);
            return promise;
        }

        async getFrameUrl(frameNumber) {
            const index = this.chunkIndexFor(frameNumber);
            const chunk = await this.getChunk(index);
            const frame = Number(frameNumber);
            if (chunk.urls.has(frame)) return chunk.urls.get(frame);
            const blob = chunk.frames.get(frame);
            if (!blob) return null;
            const url = URL.createObjectURL(blob);
            chunk.urls.set(frame, url);
            return url;
        }

        prefetchAround(frameNumber, before, after) {
            const index = this.chunkIndexFor(frameNumber);
            const from = Math.max(0, index - (before === undefined ? 1 : before));
            const to = index + (after === undefined ? 2 : after);
            for (let i = from; i <= to; i++) {
                this.getChunk(i).catch(() => {});
            }
        }

        async prefetchFrames(startFrame, count) {
            const first = this.chunkIndexFor(startFrame);
            const last = this.chunkIndexFor(Number(startFrame) + Math.max(1, count) - 1);
            for (let i = first; i <= last; i++) {
                this.getChunk(i).catch(() => {});
            }
        }

        stats() {
            const total = this.hits + this.misses;
            return {
                chunks: this.cache.size,
                hits: this.hits,
                misses: this.misses,
                hit_rate: total ? (this.hits / total) : 0,
                last_error: this.lastError ? String(this.lastError.message || this.lastError) : null
            };
        }

        _updateBadge() {
            const badge = document.getElementById('gop-cache-badge');
            if (!badge) return;
            const s = this.stats();
            badge.textContent = `CHUNKS ${s.chunks} · HIT ${Math.round(s.hit_rate * 100)}%`;
            badge.title = `Browser GOP chunk cache: ${s.chunks} chunks, ${s.hits} hits, ${s.misses} misses`;
        }
    }

    window.VideoChunkClient = VideoChunkClient;
    window.frameApiUrl = function (videoUuid, frameNumber) {
        return `/api/frame/${videoUuid}/${frameNumber}.jpg`;
    };
})();
