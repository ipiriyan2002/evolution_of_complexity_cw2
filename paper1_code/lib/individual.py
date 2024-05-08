import numpy as np
import random
import math

class Individual(object):
    def __init__(self, genotype, matrix_r, shuffle):
        self.genotype = genotype
        self.matrix_r = matrix_r
        self.fitness = 0
        self.n = len(genotype) // 2

        if shuffle:
            self.shuffled_fitness()
        else:
            self.calc_fitness()

    def calc_fitness(self, i=None, j=None):

        if (i is None) or (j is None):
            i, j = np.sum(self.get_i()), np.sum(self.get_j())

        self.fitness = self.matrix_r[i-1, j-1] * (np.float64(2)**i + np.float64(2)**j)

    def shuffled_fitness(self):
        #np.random.seed(42)
        shuffled_genotype = self.genotype.copy()
        rng = np.random.default_rng()
        rng.shuffle(shuffled_genotype)
        i, j = np.sum(shuffled_genotype[:self.n]), np.sum(shuffled_genotype[self.n:])

        self.calc_fitness(i=i, j=j)

    def update_genotype(self, genotype, shuffle=False):
        self.genotype = genotype

        if shuffle:
            self.shuffled_fitness()
        else:
            self.calc_fitness()

    def update_matrix_r(self, matrix_r):
        self.matrix_r = matrix_r

    def get_i(self):
        return self.genotype[:self.n]

    def get_j(self):
        return self.genotype[self.n:]