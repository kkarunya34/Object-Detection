from ultralytics import YOLO
import os

# 1. Load the pre-trained model
model = YOLO("yolov8n.pt") 

# 2. Train the AI on your specific 10 images
print("--- Training Started ---")
model.train(data='data.yaml', epochs=100, imgsz=640)
print("--- Training Finished ---")

# 3. Path to the image you want to test
# Place an image named 'test.jpg' in your main folder to check it
test_path = "test.jpg" 

if os.path.exists(test_path):
    # Run the detection
    results = model(test_path)
    
    # Logic: Was a human found?
    human_found = False
    for r in results:
        if len(r.boxes) > 0:
            human_found = True
            
    if human_found:
        print("\n" + "="*30)
        print("RESULT: Object was detected")
        print("="*30)
    else:
        print("\n" + "="*30)
        print("RESULT: Image was not detected")
        print("="*30)
else:
    print(f"\nPlease add a file named '{test_path}' to the folder to test.")