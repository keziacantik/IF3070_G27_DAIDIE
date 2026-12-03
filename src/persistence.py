import pickle


class Persistable:
    """Mixin untuk menyimpan dan memuat model dengan pickle.

    Gunakan hanya pada file model buatan sendiri: pickle bisa menjalankan kode
    saat dimuat, jadi jangan memuat file dari sumber yang tidak dipercaya.
    """

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)
