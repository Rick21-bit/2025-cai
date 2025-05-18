#include "../header/inference.h"
#include <stdlib.h>
#include <string.h>

void predictNextData(char *modelName) {
  float modelParameters[] = {2025, 8, 21, 2, 9, 0, 1};
  char filePath[128];
  sprintf(filePath, "../Model/Model1-2024-11-07/%s", modelName);

  TF_Status *status = TF_NewStatus();
  TF_Graph *graph = TF_NewGraph();
  TF_SessionOptions *options = TF_NewSessionOptions();
  const char *tags[] = {"serve"};

  TF_Session *session = TF_LoadSessionFromSavedModel(
      options, NULL, filePath, tags, 1, graph, NULL, status);

  if (TF_GetCode(status) != TF_OK) {
    fprintf(stderr, "Error loading model: %s\n", TF_Message(status));
    return;
  }

  int64_t inputDim[2] = {1, 7};
  size_t alloc_size = sizeof(float) * 7;
  TF_Tensor *inputTensor = TF_AllocateTensor(TF_FLOAT, inputDim, 2, alloc_size);
  float *tensorData = (float *)TF_TensorData(inputTensor);
  for (int i = 0; i < 7; i++) {
    tensorData[i] = modelParameters[i];
  }

  TF_Output inputLayer = {
      TF_GraphOperationByName(graph, "serving_default_input_layer_37"), 0};
  TF_Output outputLayer = {
      TF_GraphOperationByName(graph, "StatefulPartitionedCall_1"), 0};

  TF_Tensor *outputTensor = NULL;
  TF_SessionRun(session, NULL, &inputLayer, &inputTensor, 1, &outputLayer,
                &outputTensor, 1, NULL, 0, NULL, status);

  if (TF_GetCode(status) == TF_OK && outputTensor != NULL) {
    float *prediction = (float *)TF_TensorData(outputTensor);
    printf("Prediction: %f\n", *prediction);
  } else {
    fprintf(stderr, "Error during prediction: %s\n", TF_Message(status));
  }

  TF_DeleteTensor(inputTensor);
  if (outputTensor != NULL) TF_DeleteTensor(outputTensor);
  TF_DeleteSession(session, status);
  TF_DeleteSessionOptions(options);
  TF_DeleteGraph(graph);
  TF_DeleteStatus(status);
}

int main(void) {
  clock_t start_time = clock();
  predictNextData("");
  clock_t end_time = clock();
  double elapsed = (double)(end_time - start_time) / CLOCKS_PER_SEC;
  printf("C inference time: %f seconds\n", elapsed);
  return 0;
}
