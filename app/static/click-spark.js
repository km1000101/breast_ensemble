// ClickSpark - Vanilla JavaScript implementation
class ClickSpark {
  constructor(container, options = {}) {
    this.container = container;
    this.options = {
      sparkColor: options.sparkColor || '#fff',
      sparkSize: options.sparkSize || 10,
      sparkRadius: options.sparkRadius || 15,
      sparkCount: options.sparkCount || 8,
      duration: options.duration || 400,
      easing: options.easing || 'ease-out',
      extraScale: options.extraScale || 1.0
    };
    
    this.sparks = [];
    this.startTime = null;
    this.canvas = null;
    this.ctx = null;
    this.animationId = null;
    
    this.init();
  }

  init() {
    this.createCanvas();
    this.setupEventListeners();
    this.setupResizeObserver();
    this.startAnimation();
  }

  createCanvas() {
    this.canvas = document.createElement('canvas');
    this.canvas.style.position = 'absolute';
    this.canvas.style.top = '0';
    this.canvas.style.left = '0';
    this.canvas.style.width = '100%';
    this.canvas.style.height = '100%';
    this.canvas.style.display = 'block';
    this.canvas.style.userSelect = 'none';
    this.canvas.style.pointerEvents = 'none';
    this.canvas.style.zIndex = '1';
    
    this.container.style.position = 'relative';
    this.container.appendChild(this.canvas);
    
    this.ctx = this.canvas.getContext('2d');
    this.resizeCanvas();
  }

  setupEventListeners() {
    this.container.addEventListener('click', (e) => {
      this.handleClick(e);
    });
  }

  setupResizeObserver() {
    if (window.ResizeObserver) {
      const resizeObserver = new ResizeObserver(() => {
        this.resizeCanvas();
      });
      resizeObserver.observe(this.container);
    } else {
      window.addEventListener('resize', () => {
        this.resizeCanvas();
      });
    }
  }

  resizeCanvas() {
    const rect = this.container.getBoundingClientRect();
    const width = rect.width;
    const height = rect.height;
    
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
  }

  easeFunc(t) {
    switch (this.options.easing) {
      case 'linear':
        return t;
      case 'ease-in':
        return t * t;
      case 'ease-in-out':
        return t < 0.5 ? 2 * t * t : -1 + (4 - 2 * t) * t;
      default: // ease-out
        return t * (2 - t);
    }
  }

  handleClick(e) {
    const rect = this.canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    const now = performance.now();
    const newSparks = Array.from({ length: this.options.sparkCount }, (_, i) => ({
      x,
      y,
      angle: (2 * Math.PI * i) / this.options.sparkCount,
      startTime: now
    }));

    this.sparks.push(...newSparks);
  }

  startAnimation() {
    const animate = (timestamp) => {
      if (!this.startTime) {
        this.startTime = timestamp;
      }
      
      this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

      this.sparks = this.sparks.filter(spark => {
        const elapsed = timestamp - spark.startTime;
        if (elapsed >= this.options.duration) {
          return false;
        }

        const progress = elapsed / this.options.duration;
        const eased = this.easeFunc(progress);

        const distance = eased * this.options.sparkRadius * this.options.extraScale;
        const lineLength = this.options.sparkSize * (1 - eased);

        const x1 = spark.x + distance * Math.cos(spark.angle);
        const y1 = spark.y + distance * Math.sin(spark.angle);
        const x2 = spark.x + (distance + lineLength) * Math.cos(spark.angle);
        const y2 = spark.y + (distance + lineLength) * Math.sin(spark.angle);

        this.ctx.strokeStyle = this.options.sparkColor;
        this.ctx.lineWidth = 2;
        this.ctx.beginPath();
        this.ctx.moveTo(x1, y1);
        this.ctx.lineTo(x2, y2);
        this.ctx.stroke();

        return true;
      });

      this.animationId = requestAnimationFrame(animate);
    };

    this.animationId = requestAnimationFrame(animate);
  }

  destroy() {
    if (this.animationId) {
      cancelAnimationFrame(this.animationId);
    }
    if (this.canvas && this.canvas.parentNode) {
      this.canvas.parentNode.removeChild(this.canvas);
    }
  }
}

// Global ClickSpark implementation
class GlobalClickSpark {
  constructor(options = {}) {
    this.options = {
      sparkColor: options.sparkColor || '#7aa2f7',
      sparkSize: options.sparkSize || 8,
      sparkRadius: options.sparkRadius || 20,
      sparkCount: options.sparkCount || 12,
      duration: options.duration || 500,
      easing: options.easing || 'ease-out',
      extraScale: options.extraScale || 1.0,
      enabled: options.enabled !== false
    };
    
    this.sparks = [];
    this.startTime = null;
    this.canvas = null;
    this.ctx = null;
    this.animationId = null;
    this.isInitialized = false;
    
    this.init();
  }

  init() {
    if (this.isInitialized) return;
    
    this.createCanvas();
    this.setupEventListeners();
    this.setupResizeObserver();
    this.startAnimation();
    this.isInitialized = true;
  }

  createCanvas() {
    this.canvas = document.createElement('canvas');
    this.canvas.style.position = 'fixed';
    this.canvas.style.top = '0';
    this.canvas.style.left = '0';
    this.canvas.style.width = '100vw';
    this.canvas.style.height = '100vh';
    this.canvas.style.display = 'block';
    this.canvas.style.userSelect = 'none';
    this.canvas.style.pointerEvents = 'none';
    this.canvas.style.zIndex = '9999';
    
    document.body.appendChild(this.canvas);
    
    this.ctx = this.canvas.getContext('2d');
    this.resizeCanvas();
  }

  setupEventListeners() {
    // Listen for clicks on the entire document
    document.addEventListener('click', (e) => {
      if (!this.options.enabled) return;
      
      // Skip if clicking on elements with data-no-spark
      if (e.target.closest('[data-no-spark]')) return;
      
      this.handleClick(e);
    });
  }

  setupResizeObserver() {
    if (window.ResizeObserver) {
      const resizeObserver = new ResizeObserver(() => {
        this.resizeCanvas();
      });
      resizeObserver.observe(document.body);
    } else {
      window.addEventListener('resize', () => {
        this.resizeCanvas();
      });
    }
  }

  resizeCanvas() {
    const width = Math.max(1, Math.floor(window.innerWidth));
    const height = Math.max(1, Math.floor(window.innerHeight));
    
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
  }

  easeFunc(t) {
    switch (this.options.easing) {
      case 'linear':
        return t;
      case 'ease-in':
        return t * t;
      case 'ease-in-out':
        return t < 0.5 ? 2 * t * t : -1 + (4 - 2 * t) * t;
      default: // ease-out
        return t * (2 - t);
    }
  }

  handleClick(e) {
    const rect = this.canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    const now = performance.now();
    const newSparks = Array.from({ length: this.options.sparkCount }, (_, i) => ({
      x,
      y,
      angle: (2 * Math.PI * i) / this.options.sparkCount,
      startTime: now
    }));

    this.sparks.push(...newSparks);
  }

  startAnimation() {
    const animate = (timestamp) => {
      if (!this.startTime) {
        this.startTime = timestamp;
      }
      
      this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

      this.sparks = this.sparks.filter(spark => {
        const elapsed = timestamp - spark.startTime;
        if (elapsed >= this.options.duration) {
          return false;
        }

        const progress = elapsed / this.options.duration;
        const eased = this.easeFunc(progress);

        const distance = eased * this.options.sparkRadius * this.options.extraScale;
        const lineLength = this.options.sparkSize * (1 - eased);

        const x1 = spark.x + distance * Math.cos(spark.angle);
        const y1 = spark.y + distance * Math.sin(spark.angle);
        const x2 = spark.x + (distance + lineLength) * Math.cos(spark.angle);
        const y2 = spark.y + (distance + lineLength) * Math.sin(spark.angle);

        this.ctx.strokeStyle = this.options.sparkColor;
        this.ctx.lineWidth = 2;
        this.ctx.beginPath();
        this.ctx.moveTo(x1, y1);
        this.ctx.lineTo(x2, y2);
        this.ctx.stroke();

        return true;
      });

      this.animationId = requestAnimationFrame(animate);
    };

    this.animationId = requestAnimationFrame(animate);
  }

  updateOptions(newOptions) {
    this.options = { ...this.options, ...newOptions };
  }

  enable() {
    this.options.enabled = true;
  }

  disable() {
    this.options.enabled = false;
  }

  destroy() {
    if (this.animationId) {
      cancelAnimationFrame(this.animationId);
    }
    if (this.canvas && this.canvas.parentNode) {
      this.canvas.parentNode.removeChild(this.canvas);
    }
    this.isInitialized = false;
  }
}

// Auto-initialize ClickSpark on elements with data-click-spark attribute
document.addEventListener('DOMContentLoaded', function() {
  const elements = document.querySelectorAll('[data-click-spark]');
  elements.forEach(element => {
    const options = {
      sparkColor: element.dataset.sparkColor || '#fff',
      sparkSize: parseInt(element.dataset.sparkSize) || 10,
      sparkRadius: parseInt(element.dataset.sparkRadius) || 15,
      sparkCount: parseInt(element.dataset.sparkCount) || 8,
      duration: parseInt(element.dataset.duration) || 400,
      easing: element.dataset.easing || 'ease-out',
      extraScale: parseFloat(element.dataset.extraScale) || 1.0
    };
    
    new ClickSpark(element, options);
  });

  // Initialize global click spark effect
  window.globalClickSpark = new GlobalClickSpark({
    sparkColor: '#ffffff',
    sparkSize: 8,
    sparkRadius: 20,
    sparkCount: 8,
    duration: 500,
    easing: 'ease-out',
    extraScale: 1.0
  });
});

// Export for module usage
if (typeof module !== 'undefined' && module.exports) {
  module.exports = ClickSpark;
}
