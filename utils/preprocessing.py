"""
Image preprocessing utilities for brain MRI classification
"""
import numpy as np
import cv2
from tensorflow.keras.applications.efficientnet import preprocess_input


def preprocess_image(image, target_size=(224, 224)):
    """
    Preprocess image for EfficientNetB0 model
    
    Args:
        image: PIL Image or numpy array
        target_size: tuple (height, width)
    
    Returns:
        img_preprocessed: preprocessed image ready for model (batch)
        img_resized: resized image for display
    """
    # Convert PIL to numpy if needed
    if hasattr(image, 'convert'):
        img_array = np.array(image.convert('RGB'))
    else:
        img_array = np.array(image)
    
    # Ensure RGB
    if len(img_array.shape) == 2:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    elif img_array.shape[2] == 4:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
    
    # Resize to target size
    img_resized = cv2.resize(img_array, target_size)
    
    # Add batch dimension
    img_batch = np.expand_dims(img_resized, axis=0)
    
    # Apply EfficientNet preprocessing
    img_preprocessed = preprocess_input(img_batch.astype(np.float32))
    
    return img_preprocessed, img_resized
