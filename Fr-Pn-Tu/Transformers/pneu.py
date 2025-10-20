from sklearn.metrics import accuracy_score, precision_score, classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve
import seaborn as sns
import matplotlib.pyplot as plt

# Replace these with your true and predicted labels for Pneumonia
y_true_pneumonia = [true_labels_pneumonia]
y_pred_pneumonia = [predicted_labels_pneumonia]

# Calculate accuracy for Pneumonia model
accuracy_pneumonia = accuracy_score(y_true_pneumonia, y_pred_pneumonia)
print(f"Pneumonia Accuracy: {accuracy_pneumonia}")

# Calculate precision for Pneumonia model
precision_pneumonia = precision_score(y_true_pneumonia, y_pred_pneumonia, average='macro')
print(f"Pneumonia Precision: {precision_pneumonia}")

# Print Classification Report for Pneumonia model
print("Pneumonia Classification Report:\n", classification_report(y_true_pneumonia, y_pred_pneumonia))

# Plot Confusion Matrix for Pneumonia model
cm_pneumonia = confusion_matrix(y_true_pneumonia, y_pred_pneumonia)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_pneumonia, annot=True, fmt='d', cmap='Blues', xticklabels=['Pneumonia', 'Other'], yticklabels=['Pneumonia', 'Other'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix - Pneumonia Detection')
plt.show()

# ROC Curve for Pneumonia model
fpr_pneumonia, tpr_pneumonia, _ = roc_curve(y_true_pneumonia, y_pred_pneumonia)
roc_auc_pneumonia = auc(fpr_pneumonia, tpr_pneumonia)
plt.figure(figsize=(8, 6))
plt.plot(fpr_pneumonia, tpr_pneumonia, color='blue', lw=2, label=f'ROC curve (AUC = {roc_auc_pneumonia:.2f})')
plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve - Pneumonia')
plt.legend(loc='lower right')
plt.show()

# Precision-Recall Curve for Pneumonia model
precision_curve_pneumonia, recall_curve_pneumonia, _ = precision_recall_curve(y_true_pneumonia, y_pred_pneumonia)
plt.figure(figsize=(8, 6))
plt.plot(recall_curve_pneumonia, precision_curve_pneumonia, color='green', lw=2)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve - Pneumonia')
plt.show()
