## A Guide to TF Layers: Building a Convolutional Neural Network

원문출처: https://www.tensorflow.org/tutorials/layers

본문에서는 윗 링크의 내용을 이해하는 차원에서 정리를 하려고 한다. 
TF layers를 이용해서 어떻게 CNN을 만드는 과정을 하나하나씩 파헤쳐보자. 

일단, 데이터셋 설명부터, MNIST dataset은 65,000장의 이미지로 구성. (28x28, 0~9로 이루어진 이미지)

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
output tensor 는 **[batch_size, 28, 28, 32]** 이런형태로 다음 Layer에 전달된다.

## Pooling Layer
inputs: input tensor([batch_size, img_width, img_height, channels])
pool_size: size of max pooling filters [width, height]
strides : stride

Pooling Layer를 거친후,
output tensor는 **[batch_size, 14, 14, 32]** 로 변한다, width, height 50%씩 줄어듬

## Convolutional Layer2 and Pooling Layer2
두번째 conv layer와 pooling layer를 현재까지 만들어진 conv + pooling layer에 붙이려고 하면, 마찬가지로 conv2d()와 max_pooling2d()를 사용하면 된다. 

Conv Layer2에서는, 
* 64개의 5x5 필터를 사용 
* ReLu를 활성화 함수로 사용
* Padding은 same으로 사용. 
여기까지 오게 되면, output tensor는 **[batch_size, 14, 14, 64]** 로 됨. 

Pooling Layer2에서는, 
* Pooling Layer1과 마찬가지로 2x2 max pooling filter를 사용하고 stride도 마찬가지로 2로 설정.
여기까지 오게 되면, output tensor는 **[batch_size, 7, 7, 64]** 로 됨.

## Dense Layer(Affine Layer / Fully-connected Layer)
이번에는 dense layer를 추가해서 분류기 역할을 하도록 해보자. 
pooling layer2를 지나게 되면, **[batch_size, 7, 7, 64]** 이런결과가 나오는데, 여기서 잠깐 reshape를 좀 하자. 
[batch_size, features] 2D로 형변환을 해보자, 즉 4차원을 현재 2차원으로 줄이는 효과이다. 
**여기서 잠깐** ! 왜 변환해야 되지? 라고 할 수도 있는데, desnse layer는 Affine 혹은 fully connected layer인데, 이는 1차원 데이터를 처리한다. 따라서, dense layer에서 처리할수 있도록 하기 위해서, dimension 변환이 필요함~

`pool2_flat = tf.reshape(pool2, [-1, 7 * 7 * 64])`

pool2_flat는 **[batch_size, 3136]** 의 형태 이다. reshape도 끝났으니, 이젠 dense layer를 추가하는 작업을 하자~
이것도 별다른 것은 아니다. 

`dense = tf.layers.dense(inputs=pool2_flat, units=1024, activation=tf.nn.relu)`

* inputs: pool2로부터 온 output tensor를 받고, 
* units: 노드의 개수
* activation: 마찬가지로, relu를 사용

## Dropout Regulation 추가
이 부분 작업을 하는 목적은 성능을 올리기 위함이다. 코드는 아래와 같다. 

`dropout = tf.layers.dropout(`
    `inputs=dense, rate=0.4, training=mode == tf.estimator.ModeKeys.TRAIN)`

training 파라미터는 boolean 값을 받는데, 현재의 모드가 training모드이면, True를 받고, 아니면, False를 받는다.
여기까지 하면, dropout의 형태는 **[batch_size, 1024]** 이다.

## Logits Layer
Logits layer는 우리가 만들려고 하는 네트워크의 최종 layer이다. 코드는 아래와 같다. 

'logits = tf.layers.dense(inputs=dropout, units=10)'

inputs은 dropout으로부터 전달받고, units은 Logits layer에 node / neuron이 10개 있다는 뜻이다. 왜? 우리가 0~9까지 10개의 class로 분류하려고 하기 때문에~.
Logits layer를 거치면, output tensor은 **[batch_size, 10]** 형태로 raw 결과가 저장된다.

여기까지 하면, Network 설계까지는 끝~~~. 아직도 가야 할 길이 좀 남아있음~

## General Predictions
Logits layer로 부터 나온 raw결과를 우리는 아래와 같은 결과를 가지도록 변형해보자. 
* predicted class: 예측 된 class
* probabilities: 각 class로 분류 될 수 있는 확률.

'tf.argmax(input=logits, axis=1)'

input은 역시 logits로부터 전달받고, axis는 우리가 handle하고 싶은 축을 말한다. logits의 output이 [batch, 10] 형태인데, 우리가 관심있는것은 10개 클래스의 값이 들어있는 축이다. 따라서 axis를 1로 설정. 그러면, 10개 클래스중 값이 제일 큰 클래스의 index를 찾게 된다. 

현재까지는 class에 관해서 다룬것이고, 만약, 각 클래스로 분류될 확률을 보고 싶다면, softmax를 사용하면 된다. 

`tf.nn.softmax(logits, name="softmax_tensor")`

종합해보면, Predictions의 형태는 아래와 같다.

`predictions = {`
    `"classes": tf.argmax(input=logits, axis=1),`
    `"probabilities": tf.nn.softmax(logits, name="softmax_tensor")`
`}`

이것을 적용하면, 아래와 같다. 

`if mode == tf.estimator.ModeKeys.PREDICT:`
  `return tf.estimator.EstimatorSpec(mode=mode, predictions=predictions)`

## Calculate Loss
예측을 했는데, 실제 값과 같은지, 같지 않다면, 얼마나 차이가 있는지를 알려면, Loss 계산을 해줘야 한다.
학습과 평가 단계에서 모두 이 과정이 필요하다. 필기체 인식과 같은 multi-class 분류 문제는 cross entroy를 loss metric으로 설정한다.
아래 코드는 학습 및 평가 단계에서 cross entropy 계산을 수행하는 부분이다. 

`onehot_labels = tf.one_hot(indices=tf.cast(labels, tf.int32), depth=10)`

여기까지는 실제 이미지 라벨을 one-hot encoding 형태로 바꿔주는 역할이다. 
* indices: one-hot tensor에서 1이 들어있는 요소의 index
* depth: target class의 개수, 우리는 0~9까지 분류하고 싶기 때문에 10이다. 

다음의 코드는 실제 라벨과 logits layer에서 예측한 결과에 대해서 cross entropy를 계산하는 부분이다. 

`loss = tf.losses.softmax_cross_entropy(`
    `onehot_labels=onehot_labels, logits=logits)`

## Configure the Training Op
앞에서 loss를 계산하는 것을 보았다. 학습과정에서 이 loss를 작게하는 optimize하는 방법이 없을까?
물론 있다. 이번에는 learning rate을 0.001, SGD를 optimizer로 사용하는 방법을 소개한다. 

`optimizer = tf.train.GradientDescentOptimizer(learning_rate=0.001)`

여기까지는, GradientDescent optimizer를 사용하는데, learning_rate은 0.001로 설정한다는 말, 참고로learning_rate이 낮을 수록 학습이 더디게 진행된다. 

`train_op = optimizer.minimize(`
      `loss=loss,`
      `global_step=tf.train.get_global_step())`

여기까지는 optimizer에서 loss를 minimize하는데, predictions에서 계산한 loss를 사용한다는 말이다.

`return tf.estimator.EstimatorSpec(mode=mode, loss=loss, train_op=train_op)`

이젠, optimizer 설정이 다 되었으니, estimator에 사용하라고 알려주는 부분.

## Add evaluation metrics
Training을 시켰으면, 평가를 해줘야 하는 법. 평가를 무슨 척도로 하냐 하면, 여기서는 정확도 accuracy로 함. 

`eval_metric_ops = {`
    `"accuracy": tf.metrics.accuracy(`
        `labels=labels, predictions=predictions["classes"])}`

Dictionary형태로 evaluation metric을 설정. accuracy를 사용하겠는데, 실제 라벨과 predictions에서 나온 라벨(classes)을 이용해서 정확하게 분류했는지 아닌지를 계산하려고 함. 
설정이 끝났으니깐, 또다시 estimator에게 알려줌. 바로 아래 코드. 

`return tf.estimator.EstimatorSpec(`
    `mode=mode, loss=loss, eval_metric_ops=eval_metric_ops)`

## Training and Evaluating the CNN MNIST Classifier
네트워크 모델 설계가 끝났으니, 이젠 데이터를 넣고 학습 및 평가를 진행하자. 

### Training data를 로딩하기.
코드는 아래와 같다. 

`mnist = tf.contrib.learn.datasets.load_dataset("mnist")`

mnist에서 training data와 eval data를 추출

`train_data = mnist.train.images # Returns np.array`
`train_labels = np.asarray(mnist.train.labels, dtype=np.int32)`
`eval_data = mnist.test.images # Returns np.array`
`eval_labels = np.asarray(mnist.test.labels, dtype=np.int32)`

55,000 장의 이미지로 training하고, 10,000 장의 이미지로 평가를 할 것이다. 

## Create the Estimator
평가를 진행할 수 있도록 Estimator에게 알려주자. 

`mnist_classifier = tf.estimator.Estimator(`
    `model_fn=cnn_model_fn, model_dir="/tmp/mnist_convnet_model")`

* model_fn은 평가에 참가할 model.
* model_dir는 model data가 저장된 디렉토리를 말한다. 

## Set up a Logging Hook
CNN이 순식간에 학습이나 평가가 완료 된다면, 참 좋을텐데, 아쉽게도 그렇지 못하다. 
그래서 중간중간에 log를 찍을 필요가 있다. Predictions에서 softmax를 거친후 생기는 정보를 logging하는 것이 필요하다. 
TF에서는 tf.train.LoggingTensorHook 을 사용해서 위에서 설명한 작업을 이룰 수 있다. 
코드는 아래와 같다. 

`tensors_to_log = {"probabilities": "softmax_tensor"}`

이 코드는 내가 로깅하고 싶은 것이 softmax_tensor를 probabilities라는 key로 기록하겠다는 말이다. 
 
`logging_hook = tf.train.LoggingTensorHook(`
      `tensors=tensors_to_log, every_n_iter=50)`

* every_n_iter는 매 50번마다 기록하겠다는 뜻이다. 

여기까지면, 모든 준비는 거의 끝이다. 이제 남은 부분은 Training시키고 Evaluate 해보는 것이다. 

## Train the model
1. Training function을 정의하기

`train_input_fn = tf.estimator.inputs.numpy_input_fn(`
    `x={"x": train_data},`
    `y=train_labels,`
    `batch_size=100,`
    `num_epochs=None,`
    `shuffle=True)`

2. 정의된 training function을 기준으로 학습을 진행하기.

`mnist_classifier.train(`
    `input_fn=train_input_fn,`
    `steps=20000,`
    `hooks=[logging_hook])`

따로 더 설명이 필요한 부분이 없을 것 같아서, 평가로 이동~~

## Evaluate the Model
평가 부분은 학습 부분이랑 크게 다르지 않다. 다르다면, 입력 데이터가 다르고 num_epochs 가 1, 그리고 shuffle이 필요하지 않으므로 False라는 점이 다르다. 

`eval_input_fn = tf.estimator.inputs.numpy_input_fn(`
    `x={"x": eval_data},`
    `y=eval_labels,`
    `num_epochs=1,`
    `shuffle=False)`
`eval_results = mnist_classifier.evaluate(input_fn=eval_input_fn)`

## Run the Model
Model 설계가 모두 끝났다. 
이젠 돌리면 끝~. 







