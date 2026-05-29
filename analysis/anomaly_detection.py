import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler

# ---------------------------------------------------------
# 1. 환경 및 경로 설정
# ---------------------------------------------------------
input_file = r"c:\Users\user\lecture\Welding_Data_Set_01.xlsx"
output_dir = r"c:\Users\user\lecture\analysis"
output_file = os.path.join(output_dir, "anomaly_results.csv")
plot_file = os.path.join(output_dir, "anomaly_plot.png")

# 출력 디렉토리가 없으면 생성합니다.
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# ---------------------------------------------------------
# 2. 오토인코더(AutoEncoder) 모델 구조 정의
# ---------------------------------------------------------
# 비지도 학습 기반의 이상치 탐지를 위해 오토인코더 모델을 정의합니다.
class AutoEncoder(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(AutoEncoder, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # 신경망 컨테이너를 사용하여 인코더와 디코더를 정의합니다.
        self.AutoEncoder = nn.Sequential(
            # 인코더(Encoder) 부분: 데이터 차원을 축소하여 핵심 특성을 추출합니다.
            nn.Linear(input_size, hidden_size[0]),
            nn.RReLU(), # Leaky Rectified Linear Unit 활성화 함수
            nn.Linear(hidden_size[0], output_size),
            nn.RReLU(),
            
            # 디코더(Decoder) 부분: 축소된 특성을 다시 원래 입력 크기로 복원합니다.
            nn.Linear(output_size, hidden_size[0]),
            nn.RReLU(),
            nn.Linear(hidden_size[0], input_size)
            # 출력 부분에는 활성화 함수를 사용하지 않습니다.
        )
        
    def forward(self, inputs):
        # 모델의 순전파(forward) 연산을 수행합니다.
        output = self.AutoEncoder(inputs)
        return output

# ---------------------------------------------------------
# 3. 모델 학습을 위한 함수 정의
# ---------------------------------------------------------
def train_net(AutoEncoder, data, criterion, epochs, lr_rate):
    # 매개변수 조정 방식(Optimizer)을 Adam으로 설정합니다.
    optim = torch.optim.Adam(AutoEncoder.parameters(), lr=lr_rate)
    
    # 데이터를 배치(batch) 크기 단위로 분할하여 학습을 준비합니다.
    batch_size = 64
    data_iter = DataLoader(data, batch_size=batch_size, shuffle=True)
    
    # 정의된 에포크(epoch) 수만큼 반복 학습합니다.
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        
        for x in data_iter:
            # 매개변수의 기울기를 0으로 초기화합니다.
            optim.zero_grad()
            
            # 모델에 입력값(x[0])을 넣어 복원된 출력값을 얻습니다.
            output = AutoEncoder(x[0])
            
            # 실제 입력값과 복원된 출력값의 차이(손실)를 계산합니다.
            loss = criterion(output, x[0])
            
            # 손실값을 기준으로 매개변수를 조정합니다(역전파 및 최적화).
            loss.backward()
            optim.step()
            
            # 배치별 손실값을 누적합니다.
            running_loss += loss.item()
            
        # 각 에포크마다 평균 손실 값을 출력합니다.
        print("epoch: {}, loss: {:.2f}".format(epoch, running_loss / len(data_iter)))
        
    return AutoEncoder

def main():
    try:
        # ---------------------------------------------------------
        # 4. 데이터 로드 및 전처리
        # ---------------------------------------------------------
        print("엑셀 데이터를 불러오고 있습니다...")
        # 1차 가공 데이터(원본)를 불러옵니다.
        welding_data = pd.read_excel(input_file)
        
        # 불필요한 특성(생산품목, 작업시간, 소재두께 등)을 제외하고 4가지 변수만 남깁니다.
        # 사용할 특성: weld force(bar), weld current(kA), weld Voltage(v), weld time(ms)
        # 컬럼 이름에 맞게 선택 (예외처리를 방지하기 위해 위치 인덱스로 접근)
        new_welding_data = welding_data.iloc[:, 6:] # 통상적으로 앞의 6개 컬럼을 제외
        
        # NaN 결측치 처리 (중앙값으로 대체)
        new_welding_data = new_welding_data.fillna(new_welding_data.median())
        
        print("MinMaxScaler를 이용해 데이터를 정규화합니다...")
        # 모든 변수들을 최소-최대 정규화(MinMaxScaler)를 통해 0~1 사이의 값으로 변환합니다.
        scaler = MinMaxScaler()
        scaler.fit(new_welding_data)
        scaled_data = scaler.transform(new_welding_data)
        
        # ---------------------------------------------------------
        # 5. 훈련 및 테스트 데이터 분할
        # ---------------------------------------------------------
        print("훈련 세트와 테스트 세트로 데이터를 분할합니다...")
        # 가이드북 기준: 처음부터 8470번째까지는 훈련 세트로, 나머지는 테스트 세트로 나눔.
        train_data_array = scaled_data[:8470]
        test_data_array = scaled_data[8470:]
        
        # PyTorch 모델에 입력하기 위해 Tensor 형태로 변환합니다.
        train_data = torch.Tensor(train_data_array)
        test_data = torch.Tensor(test_data_array)
        
        # TensorDataset으로 감싸서 DataLoader에 들어갈 수 있도록 포맷팅합니다.
        train_dataset = TensorDataset(train_data)
        
        # ---------------------------------------------------------
        # 6. 하이퍼파라미터 설정 및 오토인코더 모델 초기화
        # ---------------------------------------------------------
        epoch = 50
        lr = 0.01
        input_size = train_data.shape[1] # 입력 차원의 크기 (4)
        hidden_size = [3]                # 은닉층 노드 수
        output_size = 2                  # 축소된 차원의 노드 수
        
        # 손실 함수로 평균 제곱근 오차(MSELoss)를 사용합니다.
        criterion = nn.MSELoss()
        
        # 앞서 만든 AutoEncoder 클래스를 생성합니다.
        print("오토인코더 모델 구조를 생성하고 학습을 시작합니다. (Epoch: 50)")
        model = AutoEncoder(input_size, hidden_size, output_size)
        
        # ---------------------------------------------------------
        # 7. 모델 학습 진행
        # ---------------------------------------------------------
        model = train_net(model, train_dataset, criterion, epoch, lr)
        
        # ---------------------------------------------------------
        # 8. 임계값(Threshold) 정의
        # ---------------------------------------------------------
        print("훈련 데이터를 기반으로 임계값을 설정합니다...")
        model.eval() # 모델을 평가 모드로 전환
        
        # 훈련 데이터 전체에 대한 복원 오차(Reconstruction Error)를 계산합니다.
        with torch.no_grad():
            train_output = model(train_data)
            # MSELoss가 리덕션이 기본 'mean'이므로 샘플별 계산을 위해 직접 손실을 구합니다.
            train_loss = torch.mean((train_output - train_data)**2, dim=1).numpy()
            
        # 임계값 정의: (훈련 손실의 평균) + (훈련 손실의 표준편차) * 8
        threshold = np.mean(train_loss) + np.std(train_loss) * 8
        print(f"설정된 임계값 (Threshold) : {threshold:.6f}")
        
        # ---------------------------------------------------------
        # 9. 테스트 데이터 검증 및 이상치 판별
        # ---------------------------------------------------------
        print("테스트 데이터를 사용하여 이상치를 판별합니다...")
        with torch.no_grad():
            test_output = model(test_data)
            test_loss = torch.mean((test_output - test_data)**2, dim=1).numpy()
            
        # 손실값이 임계값 이상이면 이상치(True)로 판별합니다.
        outlier_pred = test_loss >= threshold
        anomaly_count = np.sum(outlier_pred)
        print(f"테스트 데이터 총 {len(test_data)}개 중, 이상치(불량품) 발견 수: {anomaly_count}개")
        
        # ---------------------------------------------------------
        # 10. 결과 저장 및 시각화
        # ---------------------------------------------------------
        # 테스트 데이터의 원래 스케일(역변환) 값을 가져와서 결과를 매핑합니다.
        test_df_original = pd.DataFrame(
            scaler.inverse_transform(test_data_array), 
            columns=new_welding_data.columns
        )
        test_df_original['loss'] = test_loss
        test_df_original['is_anomaly'] = outlier_pred
        
        test_df_original.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"분석 결과를 {output_file} 에 저장했습니다.")
        
        # 산점도 시각화 (첫 번째 특성과 두 번째 특성 활용)
        print("시각화 그래프를 생성합니다...")
        cols = test_df_original.columns
        plt.figure(figsize=(10, 6))
        sns.scatterplot(
            x=test_df_original[cols[0]], 
            y=test_df_original[cols[1]], 
            hue=test_df_original['is_anomaly'], 
            palette={False: 'blue', True: 'red'}
        )
        plt.title('Welding Data Anomaly Detection (PyTorch AutoEncoder)')
        plt.xlabel(cols[0])
        plt.ylabel(cols[1])
        plt.legend(title='Is Anomaly', labels=['Normal', 'Anomaly'])
        
        plt.savefig(plot_file)
        plt.close()
        print(f"결과 시각화 그래프를 {plot_file} 에 저장했습니다.")
        print("모든 과정이 성공적으로 완료되었습니다!")

    except Exception as e:
        print(f"데이터 분석 중 오류가 발생했습니다: {e}")

if __name__ == "__main__":
    main()
