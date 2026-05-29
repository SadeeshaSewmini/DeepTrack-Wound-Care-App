import cv2
import numpy as np

print("Creating better test wound image...")

# Create a skin-like background
img = np.ones((500, 500, 3), dtype=np.uint8) * np.array([200, 170, 150], dtype=np.uint8)

# Draw an irregular wound shape (more realistic)
center = (250, 250)

# Main wound area
cv2.ellipse(img, center, (80, 60), 0, 0, 360, (180, 70, 70), -1)
cv2.ellipse(img, center, (70, 50), 0, 0, 360, (140, 50, 50), -1)

# Add redness around edges
for angle in range(0, 360, 30):
    x = int(250 + 85 * np.cos(np.radians(angle)))
    y = int(250 + 65 * np.sin(np.radians(angle)))
    cv2.circle(img, (x, y), 15, (200, 80, 80), -1)

# Add texture (granulation tissue)
for i in range(200):
    x = 250 + np.random.randint(-70, 70)
    y = 250 + np.random.randint(-50, 50)
    if np.sqrt((x-250)**2 + (y-250)**2) < 70:
        cv2.circle(img, (x, y), 2, (100, 40, 40), -1)

# Add some dark spots
for i in range(50):
    x = 250 + np.random.randint(-60, 60)
    y = 250 + np.random.randint(-40, 40)
    if np.sqrt((x-250)**2 + (y-250)**2) < 60:
        cv2.circle(img, (x, y), 1, (80, 30, 30), -1)

# Add irregular border
for i in range(30):
    angle = np.random.uniform(0, 360)
    r = np.random.uniform(70, 90)
    x = int(250 + r * np.cos(np.radians(angle)))
    y = int(250 + r * np.sin(np.radians(angle)))
    cv2.circle(img, (x, y), 5, (160, 60, 60), -1)

# Save the image
cv2.imwrite('better_wound_test.jpg', img)
print("✅ Created better_wound_test.jpg")

# Also create a simple circle wound (model might detect this better)
img2 = np.ones((500, 500, 3), dtype=np.uint8) * 240
cv2.circle(img2, (250, 250), 80, (200, 70, 70), -1)
cv2.circle(img2, (250, 250), 80, (120, 40, 40), 3)
cv2.imwrite('simple_wound_test.jpg', img2)
print("✅ Created simple_wound_test.jpg")