"""
Grad-CAM visualization utilities for brain tumor classification
"""
import tensorflow as tf
import numpy as np
import cv2


def make_gradcam_heatmap(img_array, model, layer_name="top_conv", pred_index=None):
    """
    Generate Grad-CAM heatmap
    
    Args:
        img_array: preprocessed image array (batch, height, width, channels)
        model: trained Keras model
        layer_name: name of target convolutional layer
        pred_index: class index to generate heatmap for (None = predicted class)
    
    Returns:
        heatmap: numpy array of heatmap values (height, width)
    """
    # Create a model that maps input to activations + predictions
    grad_model = tf.keras.models.Model(
        inputs=[model.inputs],
        outputs=[model.get_layer(layer_name).output, model.output]
    )
    
    # Compute gradients
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        
        # Use predicted class if not specified
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        
        # Get the score for the predicted class
        class_channel = predictions[:, pred_index]
    
    # Compute gradient of class score w.r.t. feature maps
    grads = tape.gradient(class_channel, conv_outputs)
    
    # Global average pooling of gradients
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Weighted combination of feature maps
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # Normalize heatmap: ReLU + scale to [0, 1]
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    
    return heatmap.numpy()


def create_gradcam_overlay(img, heatmap, alpha=0.4):
    """
    Create Grad-CAM overlay on original image
    
    Args:
        img: original image as numpy array (height, width, 3) in RGB
        heatmap: grad-cam heatmap (height, width)
        alpha: transparency of overlay (0.0 to 1.0)
    
    Returns:
        overlay_img: combined image with heatmap overlay
        heatmap_color: colored heatmap
    """
    # Resize heatmap to match image dimensions
    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    
    # Convert heatmap to RGB using JET colormap
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    
    # Ensure image is RGB (not grayscale)
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    
    # Create weighted overlay
    overlay_img = cv2.addWeighted(img, 1 - alpha, heatmap_color, alpha, 0)
    
    return overlay_img, heatmap_color
