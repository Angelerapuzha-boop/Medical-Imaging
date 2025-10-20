# Replace these with your true and predicted labels for Fracture
y_true_fracture = [true_labels_fracture]
y_pred_fracture = [predicted_labels_fracture]

# Calculate accuracy for Fracture model
accuracy_fracture = accuracy_score(y_true_fracture, y_pred_fracture)
print(f"Fracture Accuracy: {accuracy_fracture}")

# Calculate precision for Fracture model
precision_fracture = precision_score(y_true_fracture, y_pred_fracture, average='macro')
print(f"Fracture Precision: {precision_fracture}")

# Print Classification Report for Fracture model
print("Fracture Classification Report:\n", classification_report(y_true_fracture, y_pred_fracture))

# Plot Confusion Matrix for Fracture model
cm_fracture = confusion_matrix(y_true_fracture, y_pred_fracture)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_fracture, annot=True, fmt='d', cmap='Blues', xticklabels=['Fracture', 'Other'], yticklabels=['Fracture', 'Other'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix - Fracture Detection')
plt.show()

# ROC Curve for Fracture model
fpr_fracture, tpr_fracture, _ = roc_curve(y_true_fracture, y_pred_fracture)
roc_auc_fracture = auc(fpr_fracture, tpr_fracture)
plt.figure(figsize=(8, 6))
plt.plot(fpr_fracture, tpr_fracture, color='blue', lw=2, label=f'ROC curve (AUC = {roc_auc_fracture:.2f})')
plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve - Fracture')
plt.legend(loc='lower right')
plt.show()

# Precision-Recall Curve for Fracture model
precision_curve_fracture, recall_curve_fracture, _ = precision_recall_curve(y_true_fracture, y_pred_fracture)
plt.figure(figsize=(8, 6))
plt.plot(recall_curve_fracture, precision_curve_fracture, color='green', lw=2)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve - Fracture')
plt.show()
