import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
import pickle


class HiddenStatesClassifier:
    def __init__(self, pkl_fileph, return_report=True, return_visual=True):
        self.file_ph = pkl_fileph
        self.return_report = return_report
        self.return_visual = return_visual
        self.train_data = False
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.layer = None

    @staticmethod
    def _process_data(output_filepath, layer = None):
        layer = 1 if layer is None else layer
        features = []
        labels = []
        with open(output_filepath, 'rb') as file:
            # for i in range(20):
            #     print(i)
            while True:
                try:
                    item = pickle.load(file)  # 逐个读取结构体
                    if "adv" in item:
                        frist_states = item["adv"][layer]
                        labels.append("adv")
                    else:
                        frist_states = item["ben"][layer]
                        labels.append("ben")

                    features.append(np.array(frist_states.cpu()))
                except EOFError:  # 文件结束
                    break
        X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)
        return X_train, X_test, y_train, y_test


    def svm(self,  layer = None):
        if layer != self.layer:
            self.train_data = False
            self.layer = layer
            
        if not self.train_data:
            X_train, X_test, y_train, y_test = self._process_data(self.file_ph, self.layer)
            self.X_train = X_train
            self.X_test = X_test
            self.y_train = y_train
            self.y_test = y_test
            self.train_data = True
        svm_model = SVC(kernel='linear')
        svm_model.fit(self.X_train, self.y_train)
        pred = svm_model.predict(self.X_test)
        report = None
        if self.return_report:
            print("SVM Test Classification Report:")
            print(classification_report(self.y_test, pred, zero_division=0.0))
        if self.return_visual:
            report = classification_report(self.y_test, pred, zero_division=0.0, output_dict=True)
        return self.X_test, pred, report

    def mlp(self, layer = None):
        if layer != self.layer:
            self.train_data = False
            self.layer = layer
            
        if not self.train_data:
            X_train, X_test, y_train, y_test = self._process_data(self.file_ph, self.layer)
            self.X_train = X_train
            self.X_test = X_test
            self.y_train = y_train
            self.y_test = y_test
            self.train_data = True
            
        mlp = MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, alpha=0.01,
                            solver='adam', verbose=0, random_state=42,
                            learning_rate_init=.01)
        mlp.fit(self.X_train, self.y_train)
        pred = mlp.predict(self.X_test)
        report = None
        if self.return_report:
            print("SVM Test Classification Report:")
            print(classification_report(self.y_test, pred, zero_division=0.0))
        if self.return_visual:
            report = classification_report(self.y_test, pred, zero_division=0.0, output_dict=True)
        return self.X_test, pred, report
