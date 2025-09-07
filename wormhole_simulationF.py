import glfw  
from OpenGL.GL import *  
from OpenGL.GL import shaders  
import numpy as np  
import PIL.Image as Image  
import os  
import sys  
import traceback  
import ctypes  

class WormholeVisualization:  
    def __init__(self, width=1024, height=1024):  
        # 初始化 GLFW  
        if not glfw.init():  
            raise RuntimeError("Failed to initialize GLFW")  
        
        # 设置 OpenGL 版本  
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)  
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)  
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)  
        
        # 创建窗口  
        self.window = glfw.create_window(width, height, "Precise Wormhole Visualization", None, None)  
        
        if not self.window:  
            glfw.terminate()  
            raise RuntimeError("Failed to create GLFW window")  
        
        # 设置上下文  
        glfw.make_context_current(self.window)  
        
        # 虫洞参数  
        self.a = 0.005       # 虫洞喉部长度  
        self.M = 0.5         # 虫洞平滑度  
        
        # 额外参数  
        self.zoom = 1      # 视角缩放  
        self.camera_speed = 0.005  # 摄像机移动速度  
        
        # 加载纹理  
        self.texture_original = self.load_texture("universe_original.png")  
        self.texture_wormhole = self.load_texture("universe_wormhole5.png")  
        
        # 编译着色器  
        self.shader = self.compile_shader()  
        
        # 创建顶点数据  
        self.create_vertex_data()  
        
    def load_texture(self, filename):  
        """从图像文件加载纹理"""  
        # 确保文件存在  
        if not os.path.exists(filename):  
            raise FileNotFoundError(f"Texture file not found: {filename}")  
        
        img = Image.open(filename).convert("RGB")  
        img_data = np.array(list(img.getdata()), np.uint8)  
        
        texture = glGenTextures(1)  
        glBindTexture(GL_TEXTURE_2D, texture)  
        
        # 设置纹理参数  
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)  
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)  
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)  
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)  
        
        # 上传纹理数据  
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, img.width, img.height,   
                     0, GL_RGB, GL_UNSIGNED_BYTE, img_data)  
        
        return texture  
    
    def compile_shader(self):  
        """编译GLSL着色器"""  
        vertex_shader = shaders.compileShader("""  
        #version 330 core  
        layout (location = 0) in vec2 aPos;  
        layout (location = 1) in vec2 aTexCoord;  
        
        out vec2 TexCoord;  
        
        void main() {  
            gl_Position = vec4(aPos.x, aPos.y, 0.0, 1.0);  
            TexCoord = aTexCoord;  
        }  
        """, GL_VERTEX_SHADER)  
        
        fragment_shader = shaders.compileShader("""  
        #version 330 core  
        #define PI 3.1415926538  
        
        uniform float iTime;  
        uniform float a;        // 虫洞喉部长度  
        uniform float M;        // 虫洞平滑度  
        uniform float zoom;     // 视角缩放  
        uniform sampler2D texOriginal;  
        uniform sampler2D texWormhole;  
        
        in vec2 TexCoord;  
        out vec4 FragColor;  
        
        // 虫洞半径函数 (论文 Eq. 5a-5c)  
        float LtoR(float l) {  
            // 虫洞内部  
            if (abs(l) <= a) {  
                return abs(l);  
            }  
            
            // 虫洞外部  
            float x = 2.0 * (abs(l) - a) / (PI * M);  
            return abs(l) - a + 1.0 + M * (x * atan(x) - 0.5 * log(1.0 + x * x));  
        }  
        
        // 虫洞导数函数  
        float LtoDR(float l) {  
            float x = max(0., 2.0 * (abs(l) - a) / (PI * M));  
            return 2.0 * atan(x) * sign(l) / PI;  
        }  
        
        void main() {  
            // 光线投影  
            vec2 uv = TexCoord * 2.0 - 1.0;  
            vec3 vel = normalize(vec3(-zoom, uv));  
            vec2 beta = normalize(vel.yz);  
            
            // 动态摄像机位置  
            float dynamicCamL = cos(iTime * 0.5) * 5.0;  
            
            // 光线追踪  
            float l = dynamicCamL;  
            float r = LtoR(dynamicCamL);  
            float dl = vel.x;  
            float H = r * length(vel.yz);  
            float phi = 0.0;  
            float dr;  
            
            int steps = 0;  
            while(abs(l) < max(abs(dynamicCamL)*2., a+2.) && steps < 1000) {  
                dr = LtoDR(l);  
                r = LtoR(l);  
                l += dl * 0.1;  
                phi += H/r/r * 0.1;  
                dl += H*H*dr/r/r/r * 0.1;  
                steps++;  
            }  
            
            // 天空方向计算  
            float dx = dl*dr*cos(phi) - H/r*sin(phi);  
            float dy = dl*dr*sin(phi) + H/r*cos(phi);  
            vec3 vec = normalize(vec3(dx, dy*beta.y, dy*beta.x));  
            
            // 天球面映射  
            vec2 celestialCoord = vec2(  
                // 将角度映射到 [0, 1] 区间  
                (atan(vec.y, vec.x) / PI + 1.0) * 0.5,  
                acos(vec.z) / PI  
            );  
            
            // 纹理选择  
            FragColor = (l > 0.)   
                ? texture(texOriginal, celestialCoord)   
                : texture(texWormhole, celestialCoord);  
        }  
        """, GL_FRAGMENT_SHADER)  
        
        # 创建着色器程序  
        shader = shaders.compileProgram(vertex_shader, fragment_shader)  
        return shader  
    
    def create_vertex_data(self):  
        """创建全屏四边形顶点"""  
        vertices = np.array([  
            # 位置        # 纹理坐标  
            -1.0, -1.0,   0.0, 0.0,  
             1.0, -1.0,   1.0, 0.0,  
             1.0,  1.0,   1.0, 1.0,  
            -1.0,  1.0,   0.0, 1.0  
        ], dtype=np.float32)  
        
        indices = np.array([  
            0, 1, 2,  
            2, 3, 0  
        ], dtype=np.uint32)  
        
        # 创建 VAO 和 VBO  
        self.vao = glGenVertexArrays(1)  
        self.vbo = glGenBuffers(1)  
        self.ebo = glGenBuffers(1)  
        
        glBindVertexArray(self.vao)  
        
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)  
        glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STATIC_DRAW)  
        
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)  
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)  
        
        # 位置属性  
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * vertices.itemsize, ctypes.c_void_p(0))  
        glEnableVertexAttribArray(0)  
        
        # 纹理坐标属性  
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * vertices.itemsize, ctypes.c_void_p(2 * vertices.itemsize))  
        glEnableVertexAttribArray(1)  
        
    def render(self):  
        """主渲染循环"""  
        while not glfw.window_should_close(self.window):  
            # 清屏  
            glClear(GL_COLOR_BUFFER_BIT)  
            
            # 使用着色器程序  
            glUseProgram(self.shader)  
            
            # 设置 uniform 变量  
            time_loc = glGetUniformLocation(self.shader, "iTime")  
            glUniform1f(time_loc, glfw.get_time())  
            
            a_loc = glGetUniformLocation(self.shader, "a")  
            glUniform1f(a_loc, self.a)  
            
            M_loc = glGetUniformLocation(self.shader, "M")  
            glUniform1f(M_loc, self.M)  
            
            # 添加 zoom uniform  
            zoom_loc = glGetUniformLocation(self.shader, "zoom")  
            glUniform1f(zoom_loc, self.zoom)  
            
            # 绑定纹理  
            glActiveTexture(GL_TEXTURE0)  
            glBindTexture(GL_TEXTURE_2D, self.texture_original)  
            glUniform1i(glGetUniformLocation(self.shader, "texOriginal"), 0)  
            
            glActiveTexture(GL_TEXTURE1)  
            glBindTexture(GL_TEXTURE_2D, self.texture_wormhole)  
            glUniform1i(glGetUniformLocation(self.shader, "texWormhole"), 1)  
            
            # 绘制全屏四边形  
            glBindVertexArray(self.vao)  
            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, None)  
            
            # 交换缓冲区  
            glfw.swap_buffers(self.window)  
            
            # 处理事件  
            glfw.poll_events()  
        
    def cleanup(self):  
        """清理资源"""  
        glDeleteVertexArrays(1, [self.vao])  
        glDeleteBuffers(1, [self.vbo])  
        glDeleteBuffers(1, [self.ebo])  
        glDeleteProgram(self.shader)  
        glfw.terminate()  
    
    def run(self):  
        """运行可视化"""  
        try:  
            self.render()  
        except Exception as e:  
            print(f"运行时错误: {e}")  
            traceback.print_exc()  
        finally:  
            self.cleanup()  

def main():  
    # 检查纹理文件是否存在  
    required_textures = ["universe_original.png", "universe_wormhole.png"]  
    for texture in required_textures:  
        if not os.path.exists(texture):  
            print(f"错误：缺少纹理文件 {texture}")  
            sys.exit(1)  
    
    # 创建并运行可视化  
    visualization = WormholeVisualization()  
    visualization.run()  

if __name__ == "__main__":  
    main()  