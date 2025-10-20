# Replace these with your true and predicted labels for Tumor
y_true_tumor = [true_labels_tumor]
y_pred_tumor = [predicted_labels_tumor]

# Calculate accuracy for Tumor model
accuracy_tumor = accuracy_score(y_true_tumor, y_pred_tumor)
print(f"Tumor Accuracy: {accuracy_tumor}")

# Calculate precision for Tumor model
precision_tumor = precision_score(y_true_tumor, y_pred_tumor, average='macro')
print(f"Tumor Precision: {precision_tumor}")

# Print Classification Report for Tumor model
print("Tumor Classification Report:\n", classification_report(y_true_tumor, y_pred_tumor))

# Plot Confusion Matrix for Tumor model
cm_tumor = confusion_matrix(y_true_tumor, y_pred_tumor)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_tumor, annot=True, fmt='d', cmap='Blues', xticklabels=['Tumor', 'Other'], yticklabels=['Tumor', 'Other'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix - Tumor Detection')
plt.show()

# ROC Curve for Tumor model
fpr_tumor, tpr_tumor, _ = roc_curve(y_true_tumor, y_pred_tumor)
roc_auc_tumor = auc(fpr_tumor, tpr_tumor)
plt.figure(figsize=(8, 6))
plt.plot(fpr_tumor, tpr_tumor, color='blue', lw=2, label=f'ROC curve (AUC = {roc_auc_tumor:.2f})')
plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve - Tumor')
plt.legend(loc='lower right')
plt.show()

# Precision-Recall Curve for Tumor model
precision_curve_tumor, recall_curve_tumor, _ = precision_recall_curve(y_true_tumor, y_pred_tumor)
plt.figure(figsize=(8, 6))
plt.plot(recall_curve_tumor, precision_curve_tumor, color='green', lw=2)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve - Tumor')
plt.show()
