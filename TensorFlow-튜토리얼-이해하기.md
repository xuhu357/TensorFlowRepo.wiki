## A Guide to TF Layers: Building a Convolutional Neural Network

원문출처: https://www.tensorflow.org/tutorials/layers

본문에서는 윗 링크의 내용을 이해하는 차원에서 정리를 하려고 한다. 
TF layers를 이용해서 어떻게 CNN을 만드는 과정을 하나하나씩 파헤쳐보자. 

일단, 데이터셋 설명부터, MNIST dataset은 60,000장의 이미지로 구성. (28x28, 0~9로 이루어진 이미지)

CNN은 3개의 컴포넌트로 구성.
1. Conv Layer: 일반적으로 ReLU함수를 activate 함수로 사용함. 
2. Pooling Layer: dimension을 축소하는 방법으로써 Conv Layer로부터 오는 데이터를 DownSampling함. 보통은 Max-Pooling 알고리즘을 상용함.  
3. Dense Layers, 다른 말로 fully connected Layer라고 함. 이웃 계층 사이 노드가 서로서로 완전 연결된 것을 말함. 

CNN은 보통 Conv-Pooling조합으로 가다가, 뒤에 와서는 완전 연결을 사용해서 Classification 작업을 한다. 맨 나중에는 softmax를 사용해서 0~1사의 확률값을 얻게 된다. 

## Building the CNN MNIST Classifier
구성하려고 하는 Network는 아래와 같다. 
1. Convolutional Layer1: Applies 32 5x5 filters (extracting 5x5-pixel subregions), with ReLU activation function
2. Pooling Layer1: Performs max pooling with a 2x2 filter and stride of 2 (which specifies that pooled regions do not overlap)
3. Convolutional Layer2: Applies 64 5x5 filters, with ReLU activation function
4. Pooling Layer2: Again, performs max pooling with a 2x2 filter and stride of 2
5. Dense Layer1: 1,024 neurons, with dropout regularization rate of 0.4 (probability of 0.4 that any given element will be dropped during training)
6. Dense Layer2 (Logits Layer): 10 neurons, one for each digit target class (0–9).

다행히, tf.layers 모듈에서 위의 세가지 타입의 layer를 제공해준다. 
* convLayer는 con2d()로, 2D conv layer로써 , 필터의 개수, 필터의 크기, padding, activation function 을 파라미터로 받는다. 
* poolingLayer는 max_pooling2d()로, Pooling 필터 크기 및 stride를 파라미터로 받는다.
* denseLayer는 dense()로 neuron의 개수 및 activation함수를 파라미터로 받는다.

## Input Layer
4개의 파라미터 필요.
batch_size: 한번에 몇개씩 처리하겠는가
image_width: 이미지 너비
image_height: 이미지 높이
channels: sample 이미지의 색상채널, 여기서는 흑백이미지(1), RGB칼러 이미지라면(3).
  
batch_size를 -1로 설정해주면, 동적으로 그 수를 결정해준다고 함. fix하고 싶다면, fix하고 싶은 숫자로 설정하면 됨.

## Conv Layer
* inputs: 입력
* filters: 필터의 갯수
* kernel_size: 필터의 크기
* padding: valid / same, input과 output이 같게 하는게 목적이라면, same을 선택하면 됨.
* activation: 활성화 함수

Conv Layer를 거친후, 
output tensor 는 [batch_size, 28, 28, 32] 이런형태로 다음 Layer에 전달된다.

## Pooling Layer
inputs: input tensor([batch_size, img_width, img_height, channels])
pool_size: size of max pooling filters [width, height]
strides : stride

Pooling Layer를 거친후,
output tensor는 [batch_size, 14, 14, 32]로 변한다, width, height 50%씩 줄어듬

## Convolutional Layer2 and Pooling Layer2
두번째 conv layer와 pooling layer를 현재까지 만들어진 conv + pooling layer에 붙이려고 하면, 마찬가지로 conv2d()와 max_pooling2d()를 사용하면 된다. 

Conv Layer2에서는, 
* 64개의 5x5 필터를 사용 
* ReLu를 활성화 함수로 사용
* Padding은 same으로 사용. 
여기까지 오게 되면, output tensor는 [batch_size, 14, 14, 64]로 됨. 

Pooling Layer2에서는, 
* Pooling Layer1과 마찬가지로 2x2 max pooling filter를 사용하고 stride도 마찬가지로 2로 설정.
여기까지 오게 되면, output tensor는 [batch_size, 7, 7, 64]로 됨.


  




