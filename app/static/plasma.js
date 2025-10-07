// Plasma background animation - WebGL implementation
class PlasmaBackground {
  constructor(container, options = {}) {
    this.container = container;
    this.options = {
      color: options.color || '#7aa2f7',
      speed: options.speed || 1,
      direction: options.direction || 'forward',
      scale: options.scale || 0.5,
      opacity: options.opacity || 1,
      mouseInteractive: options.mouseInteractive !== false
    };
    
    this.mousePos = { x: 0, y: 0 };
    this.raf = null;
    this.startTime = 0;
    this.init();
  }

  init() {
    this.canvas = document.createElement('canvas');
    this.canvas.style.position = 'fixed';
    this.canvas.style.top = '0';
    this.canvas.style.left = '0';
    this.canvas.style.width = '100vw';
    this.canvas.style.height = '100vh';
    this.canvas.style.pointerEvents = 'none';
    this.canvas.style.zIndex = '-1';
    document.body.appendChild(this.canvas);

    this.gl = this.canvas.getContext('webgl2');
    if (!this.gl) {
      console.warn('WebGL2 not supported, falling back to WebGL');
      this.gl = this.canvas.getContext('webgl');
    }

    if (!this.gl) {
      console.error('WebGL not supported');
      return;
    }

    this.setupShaders();
    this.setupGeometry();
    this.setupUniforms();
    this.setupEventListeners();
    this.resize();
    this.startTime = performance.now();
    this.animate();
  }

  setupShaders() {
    const vertexShaderSource = `#version 300 es
      precision highp float;
      in vec2 position;
      in vec2 uv;
      out vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = vec4(position, 0.0, 1.0);
      }
    `;

    const fragmentShaderSource = `#version 300 es
      precision highp float;
      uniform vec2 iResolution;
      uniform float iTime;
      uniform vec3 uCustomColor;
      uniform float uUseCustomColor;
      uniform float uSpeed;
      uniform float uDirection;
      uniform float uScale;
      uniform float uOpacity;
      uniform vec2 uMouse;
      uniform float uMouseInteractive;
      in vec2 vUv;
      out vec4 fragColor;

      void mainImage(out vec4 o, vec2 C) {
        vec2 center = iResolution.xy * 0.5;
        C = (C - center) / uScale + center;
        
        vec2 mouseOffset = (uMouse - center) * 0.0002;
        C += mouseOffset * length(C - center) * step(0.5, uMouseInteractive);
        
        float i, d, z, T = iTime * uSpeed * uDirection;
        vec3 O, p, S;

        for (vec2 r = iResolution.xy, Q; ++i < 60.; O += o.w/d*o.xyz) {
          p = z*normalize(vec3(C-.5*r,r.y)); 
          p.z -= 4.; 
          S = p;
          d = p.y-T;
          
          p.x += .4*(1.+p.y)*sin(d + p.x*0.1)*cos(.34*d + p.x*0.05); 
          Q = p.xz *= mat2(cos(p.y+vec4(0,11,33,0)-T)); 
          z+= d = abs(sqrt(length(Q*Q)) - .25*(5.+S.y))/3.+8e-4; 
          o = 1.+sin(S.y+p.z*.5+S.z-length(S-p)+vec4(2,1,0,8));
        }
        
        o.xyz = tanh(O/1e4);
      }

      bool finite1(float x){ return !(isnan(x) || isinf(x)); }
      vec3 sanitize(vec3 c){
        return vec3(
          finite1(c.r) ? c.r : 0.0,
          finite1(c.g) ? c.g : 0.0,
          finite1(c.b) ? c.b : 0.0
        );
      }

      void main() {
        vec4 o = vec4(0.0);
        mainImage(o, gl_FragCoord.xy);
        vec3 rgb = sanitize(o.rgb);
        
        float intensity = (rgb.r + rgb.g + rgb.b) / 3.0;
        vec3 customColor = intensity * uCustomColor;
        vec3 finalColor = mix(rgb, customColor, step(0.5, uUseCustomColor));
        
        float alpha = length(rgb) * uOpacity;
        fragColor = vec4(finalColor, alpha);
      }
    `;

    const vertexShader = this.createShader(this.gl.VERTEX_SHADER, vertexShaderSource);
    const fragmentShader = this.createShader(this.gl.FRAGMENT_SHADER, fragmentShaderSource);

    this.program = this.gl.createProgram();
    this.gl.attachShader(this.program, vertexShader);
    this.gl.attachShader(this.program, fragmentShader);
    this.gl.linkProgram(this.program);

    if (!this.gl.getProgramParameter(this.program, this.gl.LINK_STATUS)) {
      console.error('Program linking failed:', this.gl.getProgramInfoLog(this.program));
    }
  }

  createShader(type, source) {
    const shader = this.gl.createShader(type);
    this.gl.shaderSource(shader, source);
    this.gl.compileShader(shader);

    if (!this.gl.getShaderParameter(shader, this.gl.COMPILE_STATUS)) {
      console.error('Shader compilation failed:', this.gl.getShaderInfoLog(shader));
      this.gl.deleteShader(shader);
      return null;
    }

    return shader;
  }

  setupGeometry() {
    // Create a full-screen quad
    const vertices = new Float32Array([
      -1, -1, 0, 0,
       1, -1, 1, 0,
      -1,  1, 0, 1,
       1,  1, 1, 1
    ]);

    this.vertexBuffer = this.gl.createBuffer();
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.vertexBuffer);
    this.gl.bufferData(this.gl.ARRAY_BUFFER, vertices, this.gl.STATIC_DRAW);

    this.positionLocation = this.gl.getAttribLocation(this.program, 'position');
    this.uvLocation = this.gl.getAttribLocation(this.program, 'uv');
  }

  setupUniforms() {
    this.uniforms = {
      iTime: this.gl.getUniformLocation(this.program, 'iTime'),
      iResolution: this.gl.getUniformLocation(this.program, 'iResolution'),
      uCustomColor: this.gl.getUniformLocation(this.program, 'uCustomColor'),
      uUseCustomColor: this.gl.getUniformLocation(this.program, 'uUseCustomColor'),
      uSpeed: this.gl.getUniformLocation(this.program, 'uSpeed'),
      uDirection: this.gl.getUniformLocation(this.program, 'uDirection'),
      uScale: this.gl.getUniformLocation(this.program, 'uScale'),
      uOpacity: this.gl.getUniformLocation(this.program, 'uOpacity'),
      uMouse: this.gl.getUniformLocation(this.program, 'uMouse'),
      uMouseInteractive: this.gl.getUniformLocation(this.program, 'uMouseInteractive')
    };

    // Convert hex color to RGB
    const hexToRgb = (hex) => {
      const result = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex);
      if (!result) return [1, 0.5, 0.2];
      return [parseInt(result[1], 16) / 255, parseInt(result[2], 16) / 255, parseInt(result[3], 16) / 255];
    };

    this.customColor = hexToRgb(this.options.color);
    this.directionMultiplier = this.options.direction === 'reverse' ? -1.0 : 1.0;
  }

  setupEventListeners() {
    if (this.options.mouseInteractive) {
      this.container.addEventListener('mousemove', (e) => {
        const rect = this.container.getBoundingClientRect();
        this.mousePos.x = e.clientX - rect.left;
        this.mousePos.y = e.clientY - rect.top;
      });
    }

    window.addEventListener('resize', () => this.resize());
  }

  resize() {
    const width = Math.max(1, Math.floor(window.innerWidth));
    const height = Math.max(1, Math.floor(window.innerHeight));
    
    this.canvas.width = width;
    this.canvas.height = height;
    this.gl.viewport(0, 0, width, height);
  }

  animate() {
    const currentTime = performance.now();
    const elapsedTime = (currentTime - this.startTime) * 0.001;

    this.gl.useProgram(this.program);

    // Set up attributes
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.vertexBuffer);
    this.gl.enableVertexAttribArray(this.positionLocation);
    this.gl.vertexAttribPointer(this.positionLocation, 2, this.gl.FLOAT, false, 16, 0);
    this.gl.enableVertexAttribArray(this.uvLocation);
    this.gl.vertexAttribPointer(this.uvLocation, 2, this.gl.FLOAT, false, 16, 8);

    // Set uniforms
    this.gl.uniform1f(this.uniforms.iTime, elapsedTime);
    this.gl.uniform2f(this.uniforms.iResolution, this.canvas.width, this.canvas.height);
    this.gl.uniform3f(this.uniforms.uCustomColor, this.customColor[0], this.customColor[1], this.customColor[2]);
    this.gl.uniform1f(this.uniforms.uUseCustomColor, 1.0);
    this.gl.uniform1f(this.uniforms.uSpeed, this.options.speed * 0.4);
    this.gl.uniform1f(this.uniforms.uDirection, this.directionMultiplier);
    this.gl.uniform1f(this.uniforms.uScale, this.options.scale);
    this.gl.uniform1f(this.uniforms.uOpacity, this.options.opacity);
    this.gl.uniform2f(this.uniforms.uMouse, this.mousePos.x, this.mousePos.y);
    this.gl.uniform1f(this.uniforms.uMouseInteractive, this.options.mouseInteractive ? 1.0 : 0.0);

    // Render
    this.gl.drawArrays(this.gl.TRIANGLE_STRIP, 0, 4);

    this.raf = requestAnimationFrame(() => this.animate());
  }

  destroy() {
    if (this.raf) {
      cancelAnimationFrame(this.raf);
    }
    if (this.canvas && this.canvas.parentNode) {
      this.canvas.parentNode.removeChild(this.canvas);
    }
  }
}

// Initialize plasma background when DOM is loaded
document.addEventListener('DOMContentLoaded', function() {
  const body = document.body;
  if (body) {
    new PlasmaBackground(body, {
      color: '#261268',
      speed: 0.8,
      opacity: 0.15,
      mouseInteractive: false
    });
  }
});
