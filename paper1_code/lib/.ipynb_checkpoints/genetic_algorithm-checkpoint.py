import numpy as np
import math
import random
import scipy as scp
import copy
from lib.individual import *


class GeneticAlgorithm:

    def __init__(self, pop_size, nuc_sites, demes, 
                 mutation_probs=0.005, migration_probs=0.005,
                 limit_gen=2000):
        assert pop_size % demes == 0, "Set population size to a number divisible by demes"
        
        self.pop_size=pop_size
        self.nuc_sites=nuc_sites
        self.demes=demes
        self.n_inds = self.pop_size // self.demes
        self.mutation_probs=mutation_probs
        self.migration_probs=migration_probs
        self.limit_gen=limit_gen

        self.n = int(self.nuc_sites //2)

        self.mutate_func = np.vectorize(self.mutate)
        
    def init_population(self, matrix_r, shuffle=False):
        return np.array([Individual(np.random.randint(0, 2, size=2*self.nuc_sites), matrix_r, shuffle) for _ in range(self.pop_size)])

    def generate_r(self):
        return np.random.uniform(0.5, 1, size=(self.nuc_sites, self.nuc_sites))

    def fp_selection(self, population, probs=None, size=1):

        if probs is None:
            fitness_scores = np.array([ind.fitness for ind in population])
    
            probs = fitness_scores / np.sum(fitness_scores)
    
            probs[probs < 0] = 0

        return population[np.random.choice(len(population), p=probs, size=size, replace=False)]

    def op_crossover(self, parent_1, parent_2, matrix_r, shuffle=False):
        random_pos = np.random.randint(0, self.nuc_sites)
    
        child_1 = np.concatenate((parent_1.genotype[:random_pos], parent_2.genotype[random_pos:]))
        #child_2 = np.concatenate((parent_2.genotype[:random_pos], parent_1.genotype[random_pos:]))
    
        return Individual(child_1, matrix_r, shuffle)#, Individual(child_2, matrix_r)

    def uni_crossover(self, parent_1, parent_2, matrix_r, shuffle=False):
        random_pos = np.random.choice(self.nuc_sites*2,size=self.nuc_sites, replace=False)

        child_1_genotype = np.zeros(self.nuc_sites * 2, dtype=np.int64)
        child_1_genotype[random_pos[:self.nuc_sites]] = parent_1.genotype[random_pos[:self.nuc_sites]]
        child_1_genotype[random_pos[self.nuc_sites:]] = parent_2.genotype[random_pos[self.nuc_sites:]]
        return Individual(child_1_genotype, matrix_r, shuffle)

    def normal_mutation(self, parent, matrix_r, shuffle=False):
        genotype = self.mutate_func(parent.genotype)
        return Individual(genotype, matrix_r, shuffle)
        
    def mutate(self, point):

        if np.random.rand() < self.mutation_probs:
            return 1 - point #np.random.randint(0, 2)
        else:
            return point
        
    def mutate_ind(self, individual, shuffle=False):
        
        genotype = self.mutate_func(individual.genotype)
        individual.update_genotype(genotype, shuffle)

        return individual

    def get_fitness_array(self, population):

        return np.array([ind.fitness for ind in population])

    def migration(self, population):

        for idx, deme in enumerate(population):

            #Get the neighbouring deme to migrate to
            island_left = population[(idx - 1)%self.n_inds]
            island_right = population[(idx + 1)%self.n_inds]
            #(idx + np.random.randint(1, self.demes - 1)) % self.demes

            #Grab random migrants from all demes
            cur_migrants = np.random.choice(self.n_inds, 2, replace=False)
            left_migrant = np.random.choice(self.n_inds, 1, replace=False)
            right_migrant = np.random.choice(self.n_inds, 1, replace=False)

            #Current migrants
            cur_migrant_left = copy.deepcopy(deme[cur_migrants[0]])
            cur_migrant_right = copy.deepcopy(deme[cur_migrants[1]])
            
            #Swap migrants
            population[idx%self.n_inds][cur_migrants[0]] = island_left[left_migrant][0]
            population[idx%self.n_inds][cur_migrants[1]] = island_right[right_migrant][0]	
            population[(idx-1)%self.n_inds][left_migrant] = cur_migrant_left
            population[(idx+1)%self.n_inds][right_migrant] = cur_migrant_right

        return np.array(population)

    def get_max_fitness(self, population):

        pop = population.flatten()
        pop_fitness = self.get_fitness_array(pop)
        max_idx = np.argmax(pop_fitness)
        max_ind = pop[max_idx]

        return max_ind, max_ind.fitness


    def run(self, crossover_method=None, debug=False, shuffle=False, multi_deme_crossover=False):
        matrix_r = self.generate_r()
        max_fitness = matrix_r[self.nuc_sites-1, self.nuc_sites-1] * (np.float64(2)**self.nuc_sites + np.float64(2)**self.nuc_sites)

        population = self.init_population(matrix_r,shuffle)
        population = np.array_split(population, self.demes)
            
        for gen in range(self.limit_gen):
            
            population = self.migration(population)
            
            for idx, deme in enumerate(population):

                #Get the fitness array for this deme
                fitness_arr = self.get_fitness_array(deme)
                #Calculate fitness for fitness proportionate selection
                probs = fitness_arr / np.sum(fitness_arr)

                #Get the elite index
                elite_index = np.argsort(fitness_arr)[-1]
                elite_ind = copy.deepcopy(deme[elite_index])

                new_deme = []
                
                for _ in range(1, len(deme)):
                    if crossover_method=="one-point":
                        parents = self.fp_selection(deme, probs=probs, size=2)
                        child = self.op_crossover(parents[0], parents[1], matrix_r,shuffle)
                        child = self.mutate_ind(child, shuffle)
                        
                        new_deme.append(child)
                    elif crossover_method=="uniform":
                        parents = self.fp_selection(deme, probs=probs, size=2)
                        child = self.uni_crossover(parents[0], parents[1], matrix_r,shuffle)
                        child = self.mutate_ind(child, shuffle)
                        
                        new_deme.append(child)
                    else:
                        parent = self.fp_selection(deme, probs=probs, size=1)[0]
                        child = self.normal_mutation(parent, matrix_r, shuffle)

                        new_deme.append(child)

                new_deme.append(elite_ind)
                new_deme = np.array(new_deme)
                population[idx] = new_deme

            #Get maximum fitness
            max_cur_ind, max_cur_fitness = self.get_max_fitness(population)

            if debug:
                print("Generation {} | best_i = {}, best_j = {} | max_fitness = {:.2f}/{:.2f}".format(
                    gen+1, max_cur_ind.get_i(), max_cur_ind.get_j(), max_cur_fitness, max_fitness
                ))

            if max_cur_fitness >= max_fitness:
                break
            
        return gen+1, max_cur_ind, max_cur_fitness, max_fitness


    def multi_deme_crossover(self, crossover_method, deme1, deme2, matrix_r , mutate=True, shuffle=False):

        new_deme1 = []
        new_deme2 = []
        #rng = np.random.default_rng()
        #rng.shuffle(deme1)
        #rng.shuffle(deme2)
        
        for parent1, parent2 in zip(deme1, deme2):

            if crossover_method=="uniform":
                child1 = self.uni_crossover(parent1, parent2, matrix_r,shuffle)
                child2 = self.uni_crossover(parent2, parent1, matrix_r,shuffle)
                
            else:
                child1 = self.op_crossover(parent1, parent2, matrix_r,shuffle)
                child2 = self.op_crossover(parent1, parent2, matrix_r,shuffle)

            if mutate:
                    child1 = self.mutate_ind(child1, shuffle)
                    child2 = self.mutate_ind(child2, shuffle)
                        
            new_deme1.append(child1)
            new_deme2.append(child2)

        return np.array(new_deme1), np.array(new_deme2)
            
    def run_multi_deme(self, crossover_method="one-point", debug=False, shuffle=False):
        matrix_r = self.generate_r()
        max_fitness = matrix_r[self.nuc_sites-1, self.nuc_sites-1] * (np.float64(2)**self.nuc_sites + np.float64(2)**self.nuc_sites)

        population = self.init_population(matrix_r,shuffle)
        population = np.array_split(population, self.demes)
            
        for gen in range(self.limit_gen):
            
            population = self.migration(population)
            deme_done = []
            
            for idx, deme in enumerate(population):

                if idx in deme_done:
                    continue
                
                random_deme = (idx + np.random.choice(self.demes, replace=False)) % self.demes
                while random_deme in deme_done:
                    random_deme = (idx + np.random.choice(self.demes, replace=False)) % self.demes
                    
                #Get the fitness array for this deme
                fitness_arr = self.get_fitness_array(deme)
                fitness_arr_2 = self.get_fitness_array(population[random_deme])
                #Calculate fitness for fitness proportionate selection
                probs = fitness_arr / np.sum(fitness_arr)
                probs_2 = fitness_arr_2 / np.sum(fitness_arr_2)

                #Get the elite index
                elite_index = np.argsort(fitness_arr)[-1]
                elite_ind = copy.deepcopy(deme[elite_index])

                elite_index_2= np.argsort(fitness_arr_2)[-1]
                elite_ind_2 = copy.deepcopy(deme[elite_index_2])

                deme_done.append(idx)
                deme_done.append(random_deme)

                deme1, deme2 = self.multi_deme_crossover(crossover_method, deme, population[random_deme], 
                                                         matrix_r, mutate=True, shuffle=shuffle)


                deme_1_replace_pos = np.argsort(self.get_fitness_array(deme1))[0]
                deme_2_replace_pos = np.argsort(self.get_fitness_array(deme2))[0]
                
                deme1[deme_1_replace_pos] = elite_ind
                deme2[deme_2_replace_pos] = elite_ind_2
                
                population[idx] = deme1
                population[random_deme] = deme2

                if len(deme_done) == len(population):
                    break

            #Get maximum fitness
            max_cur_ind, max_cur_fitness = self.get_max_fitness(population)

            if debug:
                print("Generation {} | best_i = {}, best_j = {} | max_fitness = {:.2f}/{:.2f}".format(
                    gen+1, max_cur_ind.get_i(), max_cur_ind.get_j(), max_cur_fitness, max_fitness
                ))

            if max_cur_fitness >= max_fitness:
                break
            
        return gen+1, max_cur_ind, max_cur_fitness, max_fitness