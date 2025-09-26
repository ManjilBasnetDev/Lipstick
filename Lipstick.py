import tkinter as tk
import cv2
from PIL import Image, ImageTk
import dlib
import numpy as np

class FaceDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Detection")
        
        self.canvas = tk.Canvas(root, width=640, height=480)
        self.canvas.pack()
        
        self.button = tk.Button(root, text="Apply Lipstick", command=self.toggle_button)
        self.button.pack(pady=10)
        
        # Color selection frame
        color_frame = tk.Frame(root)
        color_frame.pack(pady=5)
        
        self.color_groups = {
            "Red": [(50, 50, 255), (0, 0, 200), (0, 0, 139), (0, 0, 100)],
            "Pink": [(203, 192, 255), (147, 112, 219), (147, 20, 255), (139, 0, 139)],
            "Purple": [(221, 160, 221), (160, 32, 240), (128, 0, 128), (75, 0, 130)],
            "Dark Blue": [(210, 180, 140), (165, 42, 42), (139, 69, 19), (101, 67, 33)],
            "Sky Blue": [(255, 218, 185), (255, 165, 0), (255, 140, 0), (255, 69, 0)],
            "Nude": [(245, 245, 220), (222, 184, 135), (205, 133, 63), (160, 82, 45)]
        }
        
        self.selected_color = (0, 0, 200)
        
        for group_name, colors in self.color_groups.items():
            group_frame = tk.Frame(color_frame)
            group_frame.pack(pady=2)
            
            label = tk.Label(group_frame, text=group_name, font=("Arial", 9, "bold"))
            label.pack(side=tk.LEFT, padx=5)
            
            for i, color_value in enumerate(colors):
                shade_name = ["Light", "Medium", "Dark", "Deep"][i]
                btn = tk.Button(group_frame, text=shade_name, bg=f"#{color_value[2]:02x}{color_value[1]:02x}{color_value[0]:02x}", 
                              command=lambda c=color_value: self.select_color(c), width=8, height=1, font=("Arial", 7))
                btn.pack(side=tk.LEFT, padx=1)
        
        self.lipstick_on = False
        self.cap = cv2.VideoCapture(0)
        self.predictor = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')
        self.detector = dlib.get_frontal_face_detector()
        
        self.update_frame()
    
    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.detector(gray)
            
            for face in faces:
                x, y, w, h = face.left(), face.top(), face.width(), face.height()
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                
                landmarks = self.predictor(gray, face)
                
                lip_points = []
                for i in range(48, 68):
                    x_point = landmarks.part(i).x
                    y_point = landmarks.part(i).y
                    lip_points.append((x_point, y_point))
                
                lip_points = np.array(lip_points, dtype=np.int32)
                
                if self.lipstick_on:
                    cv2.fillPoly(frame, [lip_points], self.selected_color)
                else:
                    cv2.polylines(frame, [lip_points], True, (0, 255, 0), 2)
            
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)
            img = img.resize((640, 480))
            photo = ImageTk.PhotoImage(img)
            
            self.canvas.create_image(0, 0, anchor=tk.NW, image=photo)
            self.canvas.image = photo
        
        self.root.after(10, self.update_frame)
    
    def toggle_button(self):
        if self.button.cget("text") == "Apply Lipstick":
            self.button.config(text="Reset")
            self.lipstick_on = True
        else:
            self.button.config(text="Apply Lipstick")
            self.lipstick_on = False
    
    def select_color(self, color):
        self.selected_color = color
    
    def __del__(self):
        if hasattr(self, 'cap'):
            self.cap.release()

if __name__ == "__main__":
    root = tk.Tk()
    app = FaceDetectionApp(root)
    root.mainloop()  